# сквозной скрипт эксперимента ДЗ 5 (воспроизводимость):
# данные -> baseline -> сетка N-BEATS -> выбор по val MAE -> test -> декомпозиция
# -> проверка суммы компонент -> метрики -> артефакты в data/
# запуск: python run_experiment.py  (сиды фиксированы, seed=42)

import json
import os
import time

import numpy as np
import pandas as pd
from neuralforecast import NeuralForecast

from baseline import forecast_baseline
from config import CONFIG
from data import prepare_data
from evaluation import add_model_column, attach_actuals
from nbeats_model import (decompose_nbeats, deep_merge, forecast_nbeats,
                          last_day_sensitivity, set_seed, train_nbeats)
import point_evaluation as pe

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


def save_csv(df, name):
    path = os.path.join(DATA_DIR, name)
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"сохранено: {path} ({len(df)} строк)")
    return path


def baseline_point(data, origins, name="Seasonal naive"):
    # P50 недельного baseline как точечный прогноз (как в ДЗ 4)
    q = forecast_baseline(data, origins)
    point = q[["StockCode", "date", "origin", "p50"]].rename(columns={"p50": "point"})
    point = attach_actuals(point, data)
    return add_model_column(point, name)


def load_gru_reference(data):
    # справочная строка: GRU из ДЗ 4, её P50 как точечный прогноз
    path = os.path.join(BASE_DIR, "..", "дз4", "data", "forecasts_test.csv")
    gru = pd.read_csv(path)
    gru = gru[gru["model"] == "Нейросеть"].copy()
    gru = gru[["StockCode", "date", "origin", "p50", "actual", "group"]]
    gru = gru.rename(columns={"p50": "point"})
    gru["date"] = pd.to_datetime(gru["date"])
    gru["origin"] = pd.to_datetime(gru["origin"])
    gru["model"] = "GRU ДЗ4 (справочно)"
    return gru


def main():
    t_start = time.time()
    set_seed(CONFIG["seed"])
    os.makedirs(DATA_DIR, exist_ok=True)

    print("=== данные ===")
    data = prepare_data()
    panel = data["panel"]
    print(f"панель: {panel.shape[0]} дней x {panel.shape[1]} товаров")
    print(f"train: {data['bounds']['train_start'].date()} .. {data['bounds']['train_end'].date()}, "
          f"val: {data['bounds']['val_start'].date()} .. {data['bounds']['val_end'].date()}, "
          f"test: {data['bounds']['test_start'].date()} .. {data['bounds']['test_end'].date()}")
    print("группы:", data["item_info"]["group"].value_counts().to_dict())
    print("origins_val:", [str(o.date()) for o in data["origins_val"]])
    print("origins_test:", [str(o.date()) for o in data["origins_test"]])

    print("\n=== baseline (P50 недельный) ===")
    base_test = baseline_point(data, data["origins_test"])
    base_val = baseline_point(data, data["origins_val"])
    print("baseline val:", pe.compute_point_metrics(base_val))
    print("baseline test:", pe.compute_point_metrics(base_test))

    print("\n=== сетка N-BEATS (отбор по val MAE в штуках) ===")
    grid_rows, nfs, val_fcs, val_hists = [], [], [], []
    for i, override in enumerate(CONFIG["grid"]):
        cfg = deep_merge(CONFIG, override)
        print(f"\n--- конфигурация {i + 1}: {override} ---")
        nf, info = train_nbeats(data, override)
        fc_val = forecast_nbeats(nf, data, data["origins_val"])
        fc_val = attach_actuals(fc_val[["StockCode", "date", "origin", "point"]], data)
        m = pe.compute_point_metrics(fc_val)
        print(f"конфигурация {i + 1}: val MAE={m['MAE']:.4f}, val WAPE={m['WAPE, %']:.2f}%")
        grid_rows.append({
            "config": i + 1,
            "input_size": cfg["nbeats"]["input_size"],
            "n_blocks": str(cfg["nbeats"]["n_blocks"]),
            "lr": cfg["train"]["lr"],
            "val_MAE": m["MAE"],
            "val_WAPE_%": m["WAPE, %"],
            "train_seconds": info["train_seconds"],
            "last_step": info["last_step"],
            "best_step": info["best_step"],
            "val_loss_best_z": info["val_loss_best"],
            "val_loss_last_z": info["val_loss_last"],
        })
        nfs.append(nf)
        val_fcs.append(fc_val)
        val_hists.append(info["val_history"])

    grid_df = pd.DataFrame(grid_rows)
    save_csv(grid_df, "grid_results.csv")
    best_idx = int(grid_df["val_MAE"].idxmin())
    nf_best = nfs[best_idx]
    best_cfg = deep_merge(CONFIG, CONFIG["grid"][best_idx])
    print(f"\nлучшая конфигурация: {best_idx + 1} (val MAE={grid_df.loc[best_idx, 'val_MAE']:.4f})")
    print("параметры лучшей:", {"nbeats": best_cfg["nbeats"], "train": best_cfg["train"]})
    # кривая валидации лучшей модели (шаг, z-MAE) для ноутбука
    hist_df = pd.DataFrame(val_hists[best_idx], columns=["step", "val_loss_z"])
    save_csv(hist_df, "val_history_best.csv")

    print("\n=== прогноз лучшей модели на test ===")
    fc_test = forecast_nbeats(nf_best, data, data["origins_test"])
    neural_test = attach_actuals(fc_test[["StockCode", "date", "origin", "point"]], data)
    neural_test = add_model_column(neural_test, "NBEATS")
    print("NBEATS test:", pe.compute_point_metrics(neural_test))

    print("\n=== декомпозиция на test (все товары x все origin) ===")
    comp, sum_info = decompose_nbeats(nf_best, data, data["origins_test"])
    comp = comp.merge(
        fc_test[["StockCode", "date", "origin", "point_raw", "point"]],
        on=["StockCode", "date", "origin"], validate="one_to_one",
    )
    comp.to_parquet(os.path.join(DATA_DIR, "components_test.parquet"), index=False)
    print(f"сохранено: components_test.parquet ({len(comp)} строк)")

    # проверка суммы по сохранённым величинам (в штуках)
    diff = (comp["level"] + comp["trend"] + comp["seasonality"] - comp["point_raw"]).abs()
    sum_check = {
        "n_forecasts_checked": int(len(comp)),
        "n_items": int(comp["StockCode"].nunique()),
        "n_origins": int(comp["origin"].nunique()),
        "max_abs_diff_units": float(diff.max()),
        "mean_abs_diff_units": float(diff.mean()),
        "max_abs_diff_z": sum_info["max_abs_diff_z"],
        "components": sum_info["components"],
        "share_negative_raw_%": float(100.0 * (comp["point_raw"] < 0).mean()),
        "share_clipped_%": float(100.0 * (comp["point"] != comp["point_raw"]).mean()),
        "note": "сумма level+trend+seasonality сравнивается с сырым прогнозом point_raw; "
                "clip(max(0, .)) ломает аддитивность, поэтому проверка по point_raw",
    }
    with open(os.path.join(DATA_DIR, "sum_check.json"), "w", encoding="utf-8") as f:
        json.dump(sum_check, f, ensure_ascii=False, indent=2)
    print("проверка суммы:", json.dumps(sum_check, ensure_ascii=False))

    print("\n=== справочно: GRU из ДЗ 4 ===")
    gru = load_gru_reference(data)
    keys = ["StockCode", "date", "origin"]
    assert set(map(tuple, gru[keys].values)) == set(map(tuple, neural_test[keys].values)), \
        "товары/даты GRU ДЗ4 не совпадают с текущим test"
    assert np.allclose(gru.sort_values(keys)["actual"],
                       neural_test.sort_values(keys)["actual"]), "факты не совпали"
    print("GRU ДЗ4 test:", pe.compute_point_metrics(gru))

    forecasts = pd.concat([neural_test, base_test, gru], ignore_index=True)[pe.POINT_COLUMNS]
    save_csv(forecasts, "forecasts_test.csv")

    print("\n=== метрики ===")
    overall = pe.overall_table(forecasts)
    by_group = pe.by_group_table(forecasts)
    by_step = pe.by_step_table(forecasts)
    per_item = pe.per_item_table(forecasts)
    quantiles = pe.per_item_quantiles(per_item)
    save_csv(overall, "metrics_overall.csv")
    save_csv(by_group, "metrics_by_group.csv")
    save_csv(by_step, "metrics_by_step.csv")
    save_csv(per_item, "metrics_per_item.csv")
    save_csv(quantiles, "metrics_per_item_quantiles.csv")
    print(overall.to_string(index=False))
    print(by_group.to_string(index=False))

    # суббота: в данных нет субботних продаж, шаги 2 и 9 от четверга всегда суббота
    sat = by_step[by_step["step"].isin([2, 9])]
    print("\nшаги-субботы (факт всегда 0, WAPE не определена):")
    print(sat.to_string(index=False))
    for model in ["NBEATS", "Seasonal naive"]:
        sub = forecasts[(forecasts["model"] == model)]
        sub = pe.add_step(sub)
        sat_mean = sub[sub["step"].isin([2, 9])]["point"].mean()
        print(f"  средний прогноз {model} на субботу: {sat_mean:.3f} шт.")

    share, n_better, n_items = pe.share_better(per_item, "NBEATS", "Seasonal naive")
    print(f"\nNBEATS лучше baseline по MAE на {n_better}/{n_items} товарах ({100 * share:.1f}%)")
    better_groups = pe.share_better_by_group(per_item, "NBEATS", "Seasonal naive")
    save_csv(better_groups, "share_better_by_group.csv")
    print(better_groups.to_string(index=False))

    # прогнозы лучшей модели на val (пригодятся для ноутбука)
    val_best = add_model_column(val_fcs[best_idx], "NBEATS")
    save_csv(val_best, "val_forecasts_best.csv")

    print("\n=== сохранение и проверка load ===")
    model_dir = os.path.join(DATA_DIR, "nf_best")
    nf_best.save(model_dir, overwrite=True)
    nf_loaded = NeuralForecast.load(model_dir)
    origin0 = data["origins_test"][0]
    fc_a = forecast_nbeats(nf_best, data, [origin0])
    fc_b = forecast_nbeats(nf_loaded, data, [origin0])
    load_diff = float(np.abs(fc_a["point_raw"].values - fc_b["point_raw"].values).max())
    comp_a, _ = decompose_nbeats(nf_best, data, [origin0])
    comp_b, _ = decompose_nbeats(nf_loaded, data, [origin0])
    comp_cols = ["level", "trend", "seasonality"]
    load_comp_diff = float(np.abs(comp_a[comp_cols].values - comp_b[comp_cols].values).max())
    print(f"load -> predict: max abs diff = {load_diff:.2e}; decompose: {load_comp_diff:.2e}")
    assert load_diff == 0.0 and load_comp_diff == 0.0, "загруженная модель даёт другой прогноз"
    sum_check["load_predict_max_diff"] = load_diff
    sum_check["load_decompose_max_diff"] = load_comp_diff
    with open(os.path.join(DATA_DIR, "sum_check.json"), "w", encoding="utf-8") as f:
        json.dump(sum_check, f, ensure_ascii=False, indent=2)

    print("\n=== чувствительность к последнему дню контекста ===")
    sens_code = CONFIG["examples"]["codes"][0]
    delta = 10.0
    sens = last_day_sensitivity(nf_best, data, sens_code, origin0, delta)
    sens["origin"] = origin0
    sens["StockCode"] = sens_code
    sens["delta_units"] = delta
    save_csv(sens, "sensitivity_last_day.csv")
    base_raw = sens[sens["variant"] == "base"]["point_raw"].values
    shift_raw = sens[sens["variant"] == "shifted"]["point_raw"].values
    print(f"{sens_code}, origin {origin0.date()}, последний день +{delta} штук:")
    print(f"  изменение сырого прогноза: mean={np.mean(shift_raw - base_raw):.3f}, "
          f"min={np.min(shift_raw - base_raw):.3f}, max={np.max(shift_raw - base_raw):.3f}")
    print(f"  уровень вырос ровно на {delta} (naive last value), "
          f"тренд/сезонность тоже пересчитались")

    print("\n=== товары для разбора компонент ===")
    info = data["item_info"]
    sparse_code = info[info["group"] == "разреженные"].sort_values(
        "total_qty", ascending=False).index[0]
    example_codes = list(CONFIG["examples"]["codes"]) + [sparse_code]
    print("разреженный товар с наибольшим train total_qty:", sparse_code)
    origins_show = [data["origins_test"][0], data["origins_test"][-1]]
    examples = comp[comp["StockCode"].isin(example_codes)
                    & comp["origin"].isin(origins_show)].copy()
    save_csv(examples, "examples_components.csv")
    for code in example_codes:
        row = info.loc[code]
        print(f"\n{code}: группа={row['group']}, train total={row['total_qty']:.0f}, "
              f"mean={row['mean_qty']:.2f}, zero_share={row['zero_share']:.2f}, scale={row['scale']:.2f}")
        for origin in origins_show:
            g = examples[(examples["StockCode"] == code) & (examples["origin"] == origin)]
            print(f"  origin {origin.date()}: level={g['level'].iloc[0]:.2f}, "
                  f"trend[1..14]={g['trend'].iloc[0]:.2f}..{g['trend'].iloc[-1]:.2f}, "
                  f"seas min/max={g['seasonality'].min():.2f}/{g['seasonality'].max():.2f}, "
                  f"raw min={g['point_raw'].min():.2f}, "
                  f"отрицательных={int((g['point_raw'] < 0).sum())}/14")

    print(f"\n=== готово за {time.time() - t_start:.0f}с ===")


if __name__ == "__main__":
    main()