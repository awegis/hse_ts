# оценка точечных прогнозов: MAE и WAPE в исходных единицах (штуки)
# WAPE = 100 * sum|y - p| / sum(y) выбрана как метрика для товаров разного масштаба:
# - не зависит от масштаба товара (в отличие от MAE, которую доминируют объёмные товары)
# - определена при нулях в факте (в отличие от MAPE, который делится на y)
# - взвешивает ошибки по объёму продаж, т.е. отражает ошибку в штуках относительно спроса

import numpy as np
import pandas as pd

from config import CONFIG
from evaluation import GROUPS, attach_actuals, add_model_column  # noqa: F401 (reuse)

# единая схема точечных прогнозов
POINT_COLUMNS = ["StockCode", "date", "origin", "point", "actual", "group", "model"]
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def wape(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    total = np.sum(y)
    if total == 0:
        # WAPE не определена при нулевом факте: в данных нет продаж по субботам,
        # поэтому для шагов горизонта, всегда попадающих на субботу, возвращаем NaN
        return float("nan")
    return float(100.0 * np.sum(np.abs(y - p)) / total)


def compute_point_metrics(df):
    return {"MAE": mae(df["actual"], df["point"]),
            "WAPE, %": wape(df["actual"], df["point"])}


def add_step(df):
    df = df.copy()
    df["step"] = (df["date"] - df["origin"]).dt.days
    assert df["step"].between(1, CONFIG["horizon"]).all(), "шаг вне горизонта"
    return df


def overall_table(forecasts):
    rows = []
    for model, part in forecasts.groupby("model", sort=False):
        rows.append({"Модель": model, "Группа": "Все товары",
                     **compute_point_metrics(part)})
    return pd.DataFrame(rows)


def by_group_table(forecasts):
    rows = []
    for model, part in forecasts.groupby("model", sort=False):
        for group in GROUPS:
            sub = part[part["group"] == group]
            if len(sub) > 0:
                rows.append({"Модель": model, "Группа": group,
                             "Товаров": sub["StockCode"].nunique(),
                             **compute_point_metrics(sub)})
    return pd.DataFrame(rows)


def by_step_table(forecasts):
    df = add_step(forecasts)
    rows = []
    for model, part in df.groupby("model", sort=False):
        for step, sub in part.groupby("step"):
            rows.append({"Модель": model, "step": int(step),
                         **compute_point_metrics(sub)})
    return pd.DataFrame(rows)


def per_item_table(forecasts):
    # MAE и WAPE по каждому товару для каждой модели (все origin вместе)
    rows = []
    for (model, code), g in forecasts.groupby(["model", "StockCode"], sort=False):
        rows.append({"model": model, "StockCode": code,
                     "group": g["group"].iloc[0],
                     "total_actual": float(g["actual"].sum()),
                     **compute_point_metrics(g)})
    return pd.DataFrame(rows)


def per_item_quantiles(per_item):
    # квантили разброса per-item ошибок по каждой модели
    rows = []
    for model, g in per_item.groupby("model", sort=False):
        for metric in ["MAE", "WAPE, %"]:
            q = g[metric].quantile(QUANTILES)
            rows.append({"model": model, "metric": metric,
                         **{f"q{int(qq * 100)}": float(v) for qq, v in q.items()}})
    return pd.DataFrame(rows)


def share_better(per_item, model, baseline, metric="MAE"):
    # доля товаров, где model лучше baseline по метрике (меньше = лучше)
    wide = per_item.pivot(index="StockCode", columns="model", values=metric)
    better = wide[model] < wide[baseline]
    return float(better.mean()), int(better.sum()), len(better)


def share_better_by_group(per_item, model, baseline, metric="MAE"):
    wide = per_item.pivot(index="StockCode", columns="model", values=metric)
    groups = per_item.drop_duplicates("StockCode").set_index("StockCode")["group"]
    wide = wide.join(groups)
    rows = []
    for group in GROUPS:
        sub = wide[wide["group"] == group]
        if len(sub) > 0:
            better = sub[model] < sub[baseline]
            rows.append({"Группа": group, "Товаров": len(sub),
                         "Доля лучше baseline, %": float(100.0 * better.mean())})
    return pd.DataFrame(rows)