# глобальная GRU-модель с прямым прогнозом квантилей спроса (ДЗ 4)
# общие параметры для всех товаров, масштаб товара учитывается через log1p(y / scale)

import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from config import CONFIG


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
    np.random.seed(seed)
    torch.manual_seed(seed)


def dow_onehot(dow):
    # one-hot дня недели, 0 = понедельник
    return np.eye(7, dtype=np.float32)[dow]


def build_features(z, dow):
    # признак дня: [z, one-hot дня недели] -> 8 признаков
    oh = dow_onehot(dow)
    if oh.ndim == 2:
        oh = np.broadcast_to(oh, z.shape + (7,))
    return np.concatenate([z[..., None], oh], axis=-1).astype(np.float32)


def to_log_space(y, scale):
    # нормализация масштаба товара и сжатие тяжёлых хвостов
    return np.log1p(y / scale)


def invert_quantiles(q_log, scale, target_space="log"):
    # обратное преобразование квантилей в штуки, снизу ограничиваем нулём
    if target_space == "log":
        y = np.expm1(q_log) * scale[:, None, None]
    else:
        y = q_log * scale[:, None, None]
    y = np.clip(y, 0.0, None)
    # спрос целочисленный: квантили меньше половины единицы считаем нулём,
    # иначе нулевые дни разреженных товаров не попадают в интервал
    y[y < 0.5] = 0.0
    return y


def target_dates(origin, horizon):
    return pd.date_range(origin + pd.Timedelta(days=1), periods=horizon)


class QuantileGRU(nn.Module):
    # класс только потому, что torch требует nn.Module для параметров
    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]
        hidden = m["hidden_size"]
        gru_dropout = m["dropout"] if m["gru_layers"] > 1 else 0.0
        self.horizon = cfg["horizon"]
        self.gru = nn.GRU(
            input_size=8,
            hidden_size=hidden,
            num_layers=m["gru_layers"],
            batch_first=True,
            dropout=gru_dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + 7, m["head_hidden"]),
            nn.ReLU(),
            nn.Dropout(m["dropout"]),
            nn.Linear(m["head_hidden"], 3),
        )

    def forward(self, x, dow_target):
        # x: (B, context_len, 8), dow_target: (B, horizon)
        _, h = self.gru(x)
        h = h[-1]  # последнее скрытое состояние, (B, H)
        h_rep = h.unsqueeze(1).expand(-1, self.horizon, -1)
        dow_oh = F.one_hot(dow_target, num_classes=7).float()
        o = self.head(torch.cat([h_rep, dow_oh], dim=-1))
        # монотонные неотрицательные квантили в log-пространстве
        q10 = F.softplus(o[..., 0])
        q50 = q10 + F.softplus(o[..., 1])
        q90 = q50 + F.softplus(o[..., 2])
        return torch.stack([q10, q50, q90], dim=-1)


def pinball_loss(pred, target, taus):
    # pinball loss в log-пространстве, усреднение по батчу/шагам/квантилям
    e = target.unsqueeze(-1) - pred
    return torch.maximum(taus * e, (taus - 1) * e).mean()


def sample_batch(arr, dow, scale, context_len, horizon, batch_size, rng, target_space="log"):
    # окно строго внутри train: товар равномерно, старт равномерно из допустимых
    n_items = arr.shape[1]
    n_starts = arr.shape[0] - context_len - horizon + 1
    items = rng.integers(0, n_items, batch_size)
    starts = rng.integers(0, n_starts, batch_size)
    ctx_idx = starts[:, None] + np.arange(context_len)[None, :]
    tgt_idx = starts[:, None] + context_len + np.arange(horizon)[None, :]
    s = scale[items]
    z_ctx = to_log_space(arr[ctx_idx, items[:, None]], s[:, None])
    tgt_raw = arr[tgt_idx, items[:, None]] / s[:, None]
    z_tgt = to_log_space(arr[tgt_idx, items[:, None]], s[:, None]) if target_space == "log" else tgt_raw
    x = build_features(z_ctx, dow[ctx_idx])
    return (
        torch.from_numpy(x),
        torch.from_numpy(dow[tgt_idx]).long(),
        torch.from_numpy(z_tgt).float(),
    )


def predict_log_quantiles(model, context_y, context_dow, target_dow, scale):
    # прямой прогноз квантилей в log-пространстве, батчем по всем товарам
    z = to_log_space(context_y, scale[:, None])
    x = build_features(z, context_dow)
    with torch.no_grad():
        q = model(torch.from_numpy(x), torch.from_numpy(target_dow).long())
    return q.numpy()


def forecast_neural(model, data, origins, context_len=None):
    # прогноз на horizon дней вперёд от каждого origin, только по истории до origin
    cfg = getattr(model, "cfg", CONFIG)
    if context_len is None:
        context_len = cfg["context_len"]
    horizon = cfg["horizon"]
    panel = data["panel"]
    codes = panel.columns
    scale = data["item_info"]["scale"].reindex(codes).values
    model.eval()
    frames = []
    for origin in origins:
        hist = panel.loc[:origin].tail(context_len)
        assert len(hist) == context_len, f"не хватает истории до origin {origin}"
        dates = target_dates(origin, horizon)
        dow_tgt = np.tile(dates.dayofweek.values, (len(codes), 1))
        q_log = predict_log_quantiles(
            model, hist.values.T, hist.index.dayofweek.values, dow_tgt, scale
        )
        q = invert_quantiles(q_log, scale, cfg.get("target_space", "log"))
        frames.append(pd.DataFrame({
            "StockCode": np.repeat(codes.values, horizon),
            "date": np.tile(dates.values, len(codes)),
            "origin": origin,
            "p10": q[:, :, 0].ravel(),
            "p50": q[:, :, 1].ravel(),
            "p90": q[:, :, 2].ravel(),
        }))
    return pd.concat(frames, ignore_index=True)


def validation_metric(model, data, cfg):
    # средний pinball loss в исходных единицах по всем val origins/товарам/дням
    fc = forecast_neural(model, data, data["origins_val"], cfg["context_len"])
    taus = np.array(cfg["quantiles"], dtype=np.float64)
    panel = data["panel"]
    codes = panel.columns
    losses = []
    for origin, g in fc.groupby("origin"):
        dates = target_dates(origin, cfg["horizon"])
        y = panel.loc[dates, codes].values.T.reshape(-1)
        q = g[["p10", "p50", "p90"]].values
        e = y[:, None] - q
        losses.append(np.maximum(taus * e, (taus - 1) * e))
    return float(np.mean(np.concatenate(losses)))


def train_model(data, override=None, verbose=True):
    # обучение на train, early stopping по val, возврат лучшей модели
    cfg = deep_merge(CONFIG, override or {})
    set_seed(cfg["seed"])
    tr = cfg["train"]
    context_len = cfg["context_len"]
    horizon = cfg["horizon"]
    target_space = cfg.get("target_space", "log")

    train_panel = data["train"]
    arr = train_panel.values.astype(np.float64)
    dow = train_panel.index.dayofweek.values
    scale = data["item_info"]["scale"].reindex(train_panel.columns).values
    n_starts = len(train_panel) - context_len - horizon + 1
    assert n_starts > 0, "train короче, чем context_len + horizon"

    model = QuantileGRU(cfg)
    model.cfg = cfg
    optimizer = torch.optim.Adam(
        model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"]
    )
    taus = torch.tensor(cfg["quantiles"], dtype=torch.float32)
    rng = np.random.default_rng(cfg["seed"])

    history = {"train_loss": [], "val_metric": []}
    best_metric = float("inf")
    best_state = None
    bad_epochs = 0

    for epoch in range(1, tr["max_epochs"] + 1):
        t0 = time.time()
        model.train()
        step_losses = []
        for _ in range(tr["steps_per_epoch"]):
            x, dow_tgt, z_tgt = sample_batch(
                arr, dow, scale, context_len, horizon, tr["batch_size"], rng, target_space
            )
            optimizer.zero_grad()
            loss = pinball_loss(model(x, dow_tgt), z_tgt, taus)
            loss.backward()
            optimizer.step()
            step_losses.append(loss.item())
        train_loss = float(np.mean(step_losses))

        model.eval()
        val_metric = validation_metric(model, data, cfg)
        history["train_loss"].append(train_loss)
        history["val_metric"].append(val_metric)

        improved = val_metric < best_metric
        if improved:
            best_metric = val_metric
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if verbose:
            mark = " *" if improved else ""
            print(
                f"эпоха {epoch:2d} | train_loss={train_loss:.4f} | "
                f"val_metric={val_metric:.4f} | {time.time() - t0:.1f}с{mark}"
            )
        if bad_epochs >= tr["patience"]:
            if verbose:
                print(f"ранняя остановка: {tr['patience']} эпох без улучшения")
            break

    assert best_state is not None, "не удалось сохранить лучшую модель"
    model.load_state_dict(best_state)
    model.eval()
    if verbose:
        print(f"лучший val_metric={best_metric:.4f}")
    return model, history