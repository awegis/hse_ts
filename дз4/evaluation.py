# оценка вероятностных прогнозов: pinball loss, покрытие, ширина интервала
# все метрики считаются в исходных единицах (штуки)
# MAPE не считаем: в спросе много нулей

import os

import numpy as np
import pandas as pd

from config import CONFIG

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# единая схема прогнозов для baseline и нейросети
FORECAST_COLUMNS = ["StockCode", "date", "origin", "p10", "p50", "p90"]
GROUPS = [name for name, _, _ in CONFIG["group_bounds"]]
METRIC_COLUMNS = [
    "MAE P50", "Pinball P10", "Pinball P50", "Pinball P90",
    "Coverage P10-P90, %", "Ширина P10-P90",
]


def check_forecast_schema(forecasts):
    assert list(forecasts.columns) == FORECAST_COLUMNS, \
        "колонки прогнозов должны быть " + ", ".join(FORECAST_COLUMNS)
    assert not forecasts.isna().any().any(), "в прогнозах есть NaN"
    assert (forecasts["p10"] >= 0).all(), "p10 должен быть неотрицательным"
    assert (forecasts["p10"] <= forecasts["p50"]).all(), "p10 не должен превышать p50"
    assert (forecasts["p50"] <= forecasts["p90"]).all(), "p50 не должен превышать p90"


def attach_actuals(forecasts, data):
    df = forecasts.copy()
    panel = data["panel"]
    rows = panel.index.get_indexer(df["date"])
    cols = panel.columns.get_indexer(df["StockCode"])
    assert (rows >= 0).all(), "есть даты прогнозов вне панели"
    assert (cols >= 0).all(), "есть товары прогнозов, которых нет в панели"
    df["actual"] = panel.to_numpy(dtype=float)[rows, cols]
    df["group"] = df["StockCode"].map(data["item_info"]["group"])
    assert df["actual"].notna().all(), "в actual есть NaN"
    assert df["group"].notna().all(), "не для всех товаров заполнена группа"
    return df


def add_model_column(forecasts, name):
    df = forecasts.copy()
    df["model"] = name
    return df


def pinball_loss(y, q, tau):
    diff = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def compute_metrics(df):
    y = df["actual"].to_numpy(dtype=float)
    p10 = df["p10"].to_numpy(dtype=float)
    p50 = df["p50"].to_numpy(dtype=float)
    p90 = df["p90"].to_numpy(dtype=float)
    return {
        "MAE P50": float(np.mean(np.abs(y - p50))),
        "Pinball P10": pinball_loss(y, p10, 0.1),
        "Pinball P50": pinball_loss(y, p50, 0.5),
        "Pinball P90": pinball_loss(y, p90, 0.9),
        "Coverage P10-P90, %": float(100.0 * np.mean((y >= p10) & (y <= p90))),
        "Ширина P10-P90": float(np.mean(p90 - p10)),
    }


def build_metrics_table(forecasts):
    assert "model" in forecasts.columns, "в прогнозах нет колонки model"
    rows = []
    for model in forecasts["model"].unique():
        part = forecasts[forecasts["model"] == model]
        rows.append({"Модель": model, "Группа": "Все товары", **compute_metrics(part)})
        for group in GROUPS:
            sub = part[part["group"] == group]
            if len(sub) > 0:
                rows.append({"Модель": model, "Группа": group, **compute_metrics(sub)})
    return pd.DataFrame(rows, columns=["Модель", "Группа"] + METRIC_COLUMNS)


def overall_table(forecasts):
    table = build_metrics_table(forecasts)
    return table[table["Группа"] == "Все товары"].reset_index(drop=True)


def save_forecasts(forecasts, path):
    full_path = path if os.path.isabs(path) else os.path.join(BASE_DIR, path)
    folder = os.path.dirname(full_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    forecasts.to_csv(full_path, index=False)
    return full_path