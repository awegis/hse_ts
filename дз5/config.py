# конфиг ДЗ 5: общие правила данных из ДЗ 4 + параметры интерпретируемого N-BEATS
# блоки данных и разбиения совпадают с ДЗ 4 один в один, чтобы сравнение было честным

CONFIG = {
    "seed": 42,
    "data_cache": "data/online_retail.parquet",

    # очистка и отбор товаров (как в ДЗ 4)
    "exclude_codes": [
        "POST", "DOT", "C2", "M", "m", "BANK CHARGES",
        "AMAZONFEE", "S", "B",
        "gift_0001_10", "gift_0001_20", "gift_0001_30",
        "gift_0001_40", "gift_0001_50",
    ],
    "min_sale_days": 20,        # дней с продажами в train, чтобы войти в оценку

    # временное разбиение (как в ДЗ 4)
    "horizon": 14,
    "test_days": 56,            # 4 точки rolling-origin по 14 дней
    "val_days": 28,             # 2 точки для настройки
    "origin_stride": 14,
    "context_len": 28,          # длина контекста по умолчанию, дней

    # группы по доле нулевых дней в train (как в ДЗ 4)
    "group_bounds": [
        ("регулярные", 0.0, 0.5),
        ("умеренные", 0.5, 0.8),
        ("разреженные", 0.8, 1.01),
    ],

    "quantiles": [0.1, 0.5, 0.9],
    "scale_floor": 0.1,         # нижняя граница масштаба товара

    # интерпретируемый N-BEATS: стек тренда + стек сезонности
    # масштабирование y / scale делаем сами (identity scaler внутри модели),
    # чтобы вклады компонент складывались в прогноз точно
    "nbeats": {
        "input_size": 28,
        "stack_types": ["trend", "seasonality"],
        "n_blocks": [1, 1],
        "mlp_units": [[64, 64], [64, 64]],
        "n_polynomials": 2,     # степень полинома тренда
        "n_harmonics": 3,       # число гармоник недельной сезонности
        "scaler_type": "identity",
        "loss": "MAE",          # точечный прогноз, сравнимый с P50 baseline
    },

    # обучение
    "train": {
        "lr": 1e-3,
        "max_steps": 1500,
        "batch_size": 32,
        "windows_batch_size": 1024,
        "early_stop_patience_steps": 8,
    },

    # небольшая сетка для настройки по validation (как в ДЗ 4)
    "grid": [
        {"nbeats": {"input_size": 28}, "train": {"lr": 1e-3}},
        {"nbeats": {"input_size": 56}, "train": {"lr": 1e-3}},
        {"nbeats": {"input_size": 28, "n_blocks": [2, 2],
                   "mlp_units": [[64, 64], [64, 64], [64, 64], [64, 64]]},
         "train": {"lr": 1e-3}},
        {"nbeats": {"input_size": 28}, "train": {"lr": 3e-4}},
    ],

    # товары и точки для подробного разбора компонент
    "examples": {
        "codes": ["85123A", "23166", "84077"],  # + разреженный товар выбирается по train
        "origins": ["first", "last"],           # первая и последняя точки test
    },
}
