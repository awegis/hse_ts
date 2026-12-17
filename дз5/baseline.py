# вероятностный seasonal-naive baseline с недельной сезонностью
# для целевого дня берём эмпирические квантили спроса в тот же день недели
# по всей истории до origin включительно (expanding window, без утечек из будущего)

import numpy as np
import pandas as pd

from config import CONFIG
from evaluation import FORECAST_COLUMNS


def weekday_quantile_table(history, quantiles):
    # массив (7, число квантилей, число товаров): квантили по дням недели
    values = history.to_numpy(dtype=float)
    weekdays = history.index.dayofweek.to_numpy()
    fallback = np.quantile(values, quantiles, axis=0)
    table = np.empty((7, len(quantiles), values.shape[1]), dtype=float)
    for weekday in range(7):
        mask = weekdays == weekday
        if mask.any():
            table[weekday] = np.quantile(values[mask], quantiles, axis=0)
        else:
            # короткая история: наблюдений в этот день недели нет,
            # берём квантили всей истории до origin
            table[weekday] = fallback
    return table


def forecast_baseline(data, origins):
    quantiles = CONFIG["quantiles"]
    assert list(quantiles) == [0.1, 0.5, 0.9], "для baseline нужны квантили 0,1 / 0,5 / 0,9"
    panel = data["panel"]
    horizon = CONFIG["horizon"]
    codes = panel.columns.to_numpy()
    frames = []
    for origin in origins:
        origin = pd.Timestamp(origin)
        history = panel.loc[:origin]
        assert len(history) > 0, f"нет истории до origin {origin.date()}"
        table = weekday_quantile_table(history, quantiles)
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon, freq="D")
        # квантили дня недели целевого дня сразу для всех товаров
        preds = table[dates.dayofweek.to_numpy()]
        frames.append(pd.DataFrame({
            "StockCode": np.tile(codes, horizon),
            "date": np.repeat(dates.to_numpy(), len(codes)),
            "origin": origin,
            "p10": preds[:, 0, :].ravel(),
            "p50": preds[:, 1, :].ravel(),
            "p90": preds[:, 2, :].ravel(),
        }))
    forecasts = pd.concat(frames, ignore_index=True)[FORECAST_COLUMNS]
    assert not forecasts.isna().any().any(), "baseline вернул NaN"
    assert (forecasts["p10"] >= 0).all(), "p10 должен быть неотрицательным"
    assert (forecasts["p10"] <= forecasts["p50"]).all(), "p10 не должен превышать p50"
    assert (forecasts["p50"] <= forecasts["p90"]).all(), "p50 не должен превышать p90"
    return forecasts