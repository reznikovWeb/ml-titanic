from copy import deepcopy

from omegaconf import OmegaConf

from src.const import ClassicModels, NNModel

# ========================================
# Настройка конфигов обучения
# ========================================


base_config = {
    "general": {
        "experiment_name": "test",
        "seed": 42,
    },
    "paths": {
        "path_to_train_csv": "./data/train.csv",
        "path_to_test_csv": "./data/test.csv",
    },
    "cross_val": {
        "k": 5,
        "scoring": "f1",
        "shuffle": True,
    },
    "evaluation": {
        "test_size": 0.2,
    },
    "model": {
        "name": ClassicModels.LG_REGRESSION,
        "params": {},
    },
}

config_training = {
    "batch_size": 32,
    "epochs": 100,
    "learning_rate": 0.01,
}

config_grid_search = {
    "search": {
        "param_grid": {},
    },
}


# ========================================
# Создание конфигов
# ========================================
def create_config(
    base_config: dict,
    config_training: dict | None = None,
    config_grid_search: dict | None = None,
):
    config = deepcopy(base_config)
    model_name = config["model"]["name"]

    # Добавляем config_training, если DL
    if isinstance(model_name, NNModel):
        if config_training is None:
            raise ValueError("Для нейросети необходимо передать config_training")

        required_fields = ("batch_size", "epochs", "learning_rate")

        for req_el in required_fields:
            if config_training.get(req_el) is None:
                raise ValueError(
                    f"Заполните обязательное поле config_training: {req_el}"
                )

        config["training"] = deepcopy(config_training)

    config["search"] = deepcopy((config_grid_search or {}).get("search", {}))
    config["search"].setdefault("param_grid", {})
    return OmegaConf.create(config)


config = create_config(base_config, config_training, config_grid_search)
