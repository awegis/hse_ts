# подготовка данных: очистка, дневная панель, разбиение, группы товаров

import os
import numpy as np
import pandas as pd

from config import CONFIG

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_raw():
    # кэш parquet, иначе скачиваем из UCI (нужен интернет)
    cache = os.path.join(BASE_DIR, CONFIG["data_cache"])
    if os.path.exists(cache):
        df = pd.read_parquet(cache)
    else:
        from ucimlrepo import fetch_ucirepo
        df = fetch_ucirepo(id=352).data.original
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        df.to_parquet(cache, index=False)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def prepare_sales(data):
    # правила те же, что в ДЗ 1-3: без отмен, только положительные платные продажи
    cancelled = data["InvoiceNo"].astype(str).str.startswith("C")
    sales = data[
        (~cancelled)
        & (data["Quantity"] > 0)
        & (data["UnitPrice"] > 0)
    ].copy()
    sales = sales[~sales["StockCode"].astype(str).isin(CONFIG["exclude_codes"])]
    sales["InvoiceDate"] = pd.to_datetime(sales["InvoiceDate"])
    sales = sales.sort_values("InvoiceDate")
    return sales


def build_panel(sales):
    # дневная панель: строки - дни, столбцы - StockCode, значения - сумма Quantity
    sales = sales.copy()
    sales["day"] = sales["InvoiceDate"].dt.normalize()
    start = sales["day"].min()
    end = sales["day"].max() - pd.Timedelta(days=1)  # последний день неполный
    days = pd.date_range(start, end, freq="D")
    panel = sales.pivot_table(
        index="day", columns="StockCode", values="Quantity", aggfunc="sum"
    )
    panel = panel.reindex(days).fillna(0.0)
    panel.columns = panel.columns.astype(str)
    return panel


def make_splits(panel):
    h = CONFIG["horizon"]
    test_days = CONFIG["test_days"]
    val_days = CONFIG["val_days"]
    days = panel.index

    test_start = days[-test_days]
    val_start = days[-test_days - val_days]
    train_end = val_start - pd.Timedelta(days=1)

    train = panel.loc[:train_end]
    val = panel.loc[val_start:test_start - pd.Timedelta(days=1)]
    test = panel.loc[test_start:]

    # точки rolling-origin: последний день истории перед каждым 14-дневным окном
    stride = CONFIG["origin_stride"]
    origins_test = [test_start + pd.Timedelta(days=i * stride - 1)
                    for i in range(test_days // stride)]
    origins_val = [val_start + pd.Timedelta(days=i * stride - 1)
                   for i in range(val_days // stride)]

    bounds = {
        "train_start": days[0], "train_end": train_end,
        "val_start": val_start, "val_end": test_start - pd.Timedelta(days=1),
        "test_start": test_start, "test_end": days[-1],
    }
    return {"train": train, "val": val, "test": test,
            "bounds": bounds, "origins_test": origins_test,
            "origins_val": origins_val}


def assign_groups(zero_share):
    labels = pd.Series(index=zero_share.index, dtype=object)
    for name, lo, hi in CONFIG["group_bounds"]:
        labels[(zero_share >= lo) & (zero_share < hi)] = name
    return labels


def compute_item_info(train_panel):
    # все статистики и группы считаются только по train
    stats = pd.DataFrame({
        "total_qty": train_panel.sum(),
        "sale_days": (train_panel > 0).sum(),
        "mean_qty": train_panel.mean(),
    })
    stats["zero_share"] = 1.0 - stats["sale_days"] / len(train_panel)
    stats["scale"] = stats["mean_qty"].clip(lower=CONFIG["scale_floor"])
    stats["group"] = assign_groups(stats["zero_share"])
    return stats


def select_items(stats):
    sel = stats[stats["sale_days"] >= CONFIG["min_sale_days"]]
    return list(sel.index)


def prepare_data():
    raw = load_raw()
    sales = prepare_sales(raw)
    panel = build_panel(sales)
    splits = make_splits(panel)
    stats_all = compute_item_info(splits["train"])
    codes = select_items(stats_all)
    item_info = stats_all.loc[codes].copy()

    # оставляем только отобранные товары во всей панели
    panel = panel[codes]
    for key in ["train", "val", "test"]:
        splits[key] = splits[key][codes]

    return {
        "raw": raw, "sales": sales, "panel": panel,
        "train": splits["train"], "val": splits["val"], "test": splits["test"],
        "bounds": splits["bounds"],
        "origins_test": splits["origins_test"], "origins_val": splits["origins_val"],
        "item_info": item_info, "stats_all": stats_all,
    }