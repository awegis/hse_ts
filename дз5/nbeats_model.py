# интерпретируемый N-BEATS: стек тренда + стек сезонности (ДЗ 5)
# прогноз = уровень (naive: последнее значение контекста) + вклад тренд-блока
#           + вклад сезонность-блока
# масштабирование z = y / scale делаем сами, внутри модели identity scaler,
# чтобы вклады компонент складывались в прогноз точно (без сдвига скейлера)

import copy
import logging
import random
import time

import numpy as np
import pandas as pd
import torch
from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MAE
from neuralforecast.models import NBEATS
from neuralforecast.tsdataset import TimeSeriesDataset

from config import CONFIG

# убираем служебные сообщения lightning, чтобы не засорять вывод эксперимента
logging.getLogger("lightning").setLevel(logging.ERROR)
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

# имена компонент в порядке decompose: уровень, тренд, сезонность
COMPONENTS = ["level", "trend", "seasonality"]


def deep_merge(base, override):
    # глубокое слияние конфига с переопределениями для сетки гиперпараметров
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def panel_to_long(panel, scale):
    # широкая панель (дни x товары) -> long-формат в z-пространстве
    z = panel.div(scale.reindex(panel.columns), axis=1)
    z = z.rename_axis("ds").reset_index()
    long = z.melt(id_vars="ds", var_name="unique_id", value_name="y")
    long = long[["unique_id", "ds", "y"]]
    long = long.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    assert not long["y"].isna().any().any(), "в long-формате есть NaN"
    return long


def build_nbeats(cfg):
    nb = cfg["nbeats"]
    tr = cfg["train"]
    model = NBEATS(
        h=cfg["horizon"],
        input_size=nb["input_size"],
        stack_types=nb["stack_types"],
        n_blocks=nb["n_blocks"],
        mlp_units=nb["mlp_units"],
        n_polynomials=nb["n_polynomials"],
        n_harmonics=nb["n_harmonics"],
        scaler_type=nb["scaler_type"],   # identity: вклады не искажаются скейлером
        loss=MAE(),                      # точечный прогноз, сравнимый с P50 baseline
        learning_rate=tr["lr"],
        max_steps=tr["max_steps"],
        batch_size=tr["batch_size"],
        windows_batch_size=tr["windows_batch_size"],
        early_stop_patience_steps=tr["early_stop_patience_steps"],
        val_check_steps=tr.get("val_check_steps", 100),
        random_seed=cfg["seed"],
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        enable_checkpointing=False,
    )
    return model


def train_nbeats(data, override=None, verbose=True):
    # fit на train+val: последние val_days дней уходят на early stopping,
    # обучение идёт только по train (как в ДЗ 4)
    cfg = deep_merge(CONFIG, override or {})
    set_seed(cfg["seed"])
    train_val = pd.concat([data["train"], data["val"]])
    long = panel_to_long(train_val, data["item_info"]["scale"])
    nf = NeuralForecast(models=[build_nbeats(cfg)], freq="D")
    t0 = time.time()
    nf.fit(df=long, val_size=cfg["val_days"])
    seconds = time.time() - t0

    # кривая валидации встроена в модель: (шаг, val_loss в z-пространстве)
    val_history = [(int(s), float(v)) for s, v in nf.models[0].valid_trajectories]
    best_step, best_val = (None, None)
    if val_history:
        best_step, best_val = min(val_history, key=lambda t: t[1])
    info = {
        "train_seconds": round(seconds, 1),
        "val_loss_last": val_history[-1][1] if val_history else None,
        "val_loss_best": best_val,
        "best_step": best_step,
        "last_step": val_history[-1][0] if val_history else None,
        "n_val_checks": len(val_history),
        "val_history": val_history,
    }
    if verbose:
        print(f"обучение завершено за {seconds:.0f}с | "
              f"val_loss (z-MAE): последний={info['val_loss_last']:.4f}, "
              f"лучший={info['val_loss_best']:.4f} на шаге {info['best_step']} | "
              f"проверок валидации={info['n_val_checks']}")
    return nf, info


def _predict_wide(nf, long, codes, dates):
    # predict -> широкая матрица (товары x даты), порядок как в panel
    fc = nf.predict(df=long).reset_index(drop=True)
    assert "NBEATS" in fc.columns, f"нет колонки NBEATS: {list(fc.columns)}"
    wide = fc.pivot(index="unique_id", columns="ds", values="NBEATS")
    wide = wide.reindex(index=codes, columns=dates)
    assert not wide.isna().any().any(), "predict вернул не все товары/даты"
    return wide.to_numpy(dtype=float)


def forecast_nbeats(nf, data, origins):
    # прогноз на horizon дней от каждого origin, только по истории до origin
    # point_raw - сырой прогноз в штуках, point - с обрезкой отрицательных нулём
    panel = data["panel"]
    codes = panel.columns
    scale = data["item_info"]["scale"].reindex(codes).to_numpy()
    h = CONFIG["horizon"]
    input_size = nf.models[0].input_size
    frames = []
    for origin in origins:
        origin = pd.Timestamp(origin)
        hist = panel.loc[:origin]
        assert len(hist) >= input_size, \
            f"не хватает истории до origin {origin.date()}"
        long = panel_to_long(hist, data["item_info"]["scale"])
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=h, freq="D")
        raw = _predict_wide(nf, long, codes, dates) * scale[:, None]
        frames.append(pd.DataFrame({
            "StockCode": np.repeat(codes.values, h),
            "date": np.tile(dates.values, len(codes)),
            "origin": origin,
            "point_raw": raw.ravel(),
            "point": np.clip(raw, 0.0, None).ravel(),
        }))
    forecasts = pd.concat(frames, ignore_index=True)
    assert not forecasts.isna().any().any(), "прогнозы содержат NaN"
    return forecasts


def _block_kinds(model):
    # типы блоков по их базису: trend / seasonality / identity
    return [type(b.basis).__name__.replace("Basis", "").lower()
            for b in model.blocks]


def _component_names(model):
    # имена компонент в порядке decompose: уровень + вклад каждого блока;
    # если блоков одного типа несколько, они нумеруются (trend_1, trend_2, ...)
    kinds = _block_kinds(model)
    names = ["level"]
    for i, kind in enumerate(kinds):
        if kinds.count(kind) > 1:
            names.append(f"{kind}_{kinds[:i].count(kind) + 1}")
        else:
            names.append(kind)
    return names


def decompose_nbeats(nf, data, origins):
    # вклады компонент для всех товаров сразу, в штуках
    # возвращает (таблица компонент, информация о проверке суммы)
    # колонки level/trend/seasonality - агрегаты по стекам (сумма блоков стека),
    # отдельные блоки сохраняются как trend_1, trend_2, ... если их несколько
    panel = data["panel"]
    codes = panel.columns
    scale = data["item_info"]["scale"].reindex(codes).to_numpy()
    h = CONFIG["horizon"]
    model = nf.models[0]
    names = _component_names(model)
    n_comp = len(names)
    kinds = _block_kinds(model)
    frames = []
    max_diff_z = 0.0
    max_diff_units = 0.0
    for origin in origins:
        origin = pd.Timestamp(origin)
        hist = panel.loc[:origin]
        long = panel_to_long(hist, data["item_info"]["scale"])
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=h, freq="D")

        dataset, indices, *_ = TimeSeriesDataset.from_df(long)
        parts = model.decompose(dataset=dataset)   # (n_серий, n_comp, h), z-пространство
        assert parts.shape == (len(codes), n_comp, h), \
            f"ожидали форму ({len(codes)}, {n_comp}, {h}), получили {parts.shape}"

        # порядок серий в decompose задаётся indices; проверяем его эмпирически:
        # уровень = последнее значение истории в z-пространстве, повторённое h раз
        order = pd.Index(indices)
        last_z = (hist.iloc[-1] / data["item_info"]["scale"]).reindex(order).to_numpy()
        assert np.allclose(parts[:, 0, :], last_z[:, None], rtol=1e-5, atol=1e-6), \
            "уровень не совпал с последним значением истории: порядок серий другой"

        # переставляем в порядок панели и переводим в штуки
        pos = order.get_indexer(codes)
        assert (pos >= 0).all(), "не все товары нашлись в decompose"
        parts = parts[pos]
        parts_units = parts * scale[:, None, None]

        # сумма компонент должна равняться сырому прогнозу (до clip)
        raw_z = _predict_wide(nf, long, codes, dates)
        sum_z = parts.sum(axis=1)
        diff_z = np.abs(sum_z - raw_z)
        max_diff_z = max(max_diff_z, float(diff_z.max()))
        max_diff_units = max(max_diff_units, float((diff_z * scale[:, None]).max()))
        assert np.allclose(sum_z, raw_z, rtol=1e-4, atol=1e-4), \
            "сумма компонент не сходится с прогнозом"

        block = pd.DataFrame({
            "StockCode": np.repeat(codes.values, h),
            "origin": origin,
            "date": np.tile(dates.values, len(codes)),
            "step": np.tile(np.arange(1, h + 1), len(codes)),
        })
        for j, name in enumerate(names):
            block[name] = parts_units[:, j, :].ravel()
        # агрегаты по стекам: сумма блоков одного типа
        for kind in ["trend", "seasonality"]:
            cols = [names[1 + i] for i, k in enumerate(kinds) if k == kind]
            if cols and kind not in block.columns:
                block[kind] = block[cols].sum(axis=1)
        frames.append(block)
    comp = pd.concat(frames, ignore_index=True)
    front = ["StockCode", "origin", "date", "step", "level", "trend", "seasonality"]
    comp = comp[front + [c for c in comp.columns if c not in front]]
    info = {"max_abs_diff_z": max_diff_z, "max_abs_diff_units": max_diff_units,
            "components": names}
    return comp, info


def last_day_sensitivity(nf, data, code, origin, delta):
    # чувствительность к последнему дню контекста: сдвигаем последнее значение
    # истории товара на delta штук и смотрим, как меняется прогноз и компоненты
    # (модель не переобучаем, уровень = naive last value)
    panel = data["panel"]
    scale = data["item_info"]["scale"]
    h = CONFIG["horizon"]
    origin = pd.Timestamp(origin)
    hist = panel.loc[:origin, [code]]
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=h, freq="D")
    kinds = _block_kinds(nf.models[0])
    trend_rows = [1 + i for i, k in enumerate(kinds) if k == "trend"]
    seas_rows = [1 + i for i, k in enumerate(kinds) if k == "seasonality"]

    rows = []
    for label, shift in [("base", 0.0), ("shifted", delta)]:
        h2 = hist.copy()
        h2.iloc[-1, 0] += shift
        long = panel_to_long(h2, scale)
        raw = _predict_wide(nf, long, pd.Index([code]), dates)[0] * scale[code]
        dataset, indices, *_ = TimeSeriesDataset.from_df(long)
        parts = nf.models[0].decompose(dataset=dataset)[0] * scale[code]
        rows.append(pd.DataFrame({
            "variant": label,
            "step": np.arange(1, h + 1),
            "point_raw": raw,
            "level": parts[0],
            "trend": parts[trend_rows].sum(axis=0),
            "seasonality": parts[seas_rows].sum(axis=0),
        }))
    return pd.concat(rows, ignore_index=True)