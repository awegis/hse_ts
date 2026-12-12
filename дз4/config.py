# конфиг ДЗ 4: все основные гиперпараметры в одном месте

CONFIG = {
    "seed": 42,
    "data_cache": "data/online_retail.parquet",

    # очистка и отбор товаров
    "exclude_codes": [
        "POST", "DOT", "C2", "M", "m", "BANK CHARGES",
        "AMAZONFEE", "S", "B",
        "gift_0001_10", "gift_0001_20", "gift_0001_30",
        "gift_0001_40", "gift_0001_50",
    ],
    "min_sale_days": 20,        # дней с продажами в train, чтобы войти в оценку

    # временное разбиение
    "horizon": 14,
    "test_days": 56,            # 4 точки rolling-origin по 14 дней
    "val_days": 28,             # 2 точки для настройки
    "origin_stride": 14,
    "context_len": 28,          # длина контекста нейросети, дней

    # группы по доле нулевых дней в train
    "group_bounds": [
        ("регулярные", 0.0, 0.5),
        ("умеренные", 0.5, 0.8),
        ("разреженные", 0.8, 1.01),
    ],

    "quantiles": [0.1, 0.5, 0.9],
    "scale_floor": 0.1,         # нижняя граница масштаба товара

    # архитектура глобальной GRU-модели с квантильной головой
    "model": {
        "hidden_size": 48,
        "gru_layers": 1,
        "head_hidden": 48,
        "dropout": 0.1,
    },

    # обучение
    "train": {
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "batch_size": 256,
        "steps_per_epoch": 100,
        "max_epochs": 30,
        "patience": 6,
    },

    # небольшая сетка для настройки по validation
    "grid": [
        {"context_len": 28, "model": {"hidden_size": 32}, "train": {"lr": 1e-3}},
        {"context_len": 28, "model": {"hidden_size": 48}, "train": {"lr": 1e-3}},
        {"context_len": 56, "model": {"hidden_size": 48}, "train": {"lr": 1e-3}},
        {"context_len": 28, "model": {"hidden_size": 48}, "train": {"lr": 3e-4}},
    ],
}