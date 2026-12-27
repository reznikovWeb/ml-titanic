from omegaconf import OmegaConf
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.const import ClassicModels, NNModel


def get_nn_model(config):
    from src.dl import MLP, TorchClassifier

    return TorchClassifier(
        model_class=MLP,
        model_params=OmegaConf.to_container(config.model.params, resolve=True),
        batch_size=config.training.batch_size,
        epochs=config.training.epochs,
        learning_rate=config.training.learning_rate,
        random_state=config.general.seed,
    )


def get_model(config):
    model_name = config.model.name
    if model_name == NNModel.MLP:
        return get_nn_model(config)
    if not isinstance(model_name, ClassicModels):
        raise TypeError(f"Unknown model: {model_name!r}")

    params = OmegaConf.to_container(config.model.params, resolve=True)
    return _classic_model(model_name, params, config.general.seed)


def _classic_model(model_name, params, seed):
    if model_name == ClassicModels.VOTING:
        members = [
            ("rf", "random_forest", ClassicModels.RANDOM_FOREST),
            ("lr", "logistic_regression", ClassicModels.LG_REGRESSION),
        ]
        estimators = [
            (alias, _classic_model(model, params.pop(name, {}), seed))
            for alias, name, model in members
        ]
        params.setdefault("voting", "soft")
        return VotingClassifier(estimators=estimators, **params)

    # Загружаем библиотеки с разными версиями OpenMP только для выбранной модели.
    if model_name == ClassicModels.XGBOOST:
        from xgboost import XGBClassifier

        params.setdefault("random_state", seed)
        return XGBClassifier(**params)

    if model_name == ClassicModels.CATBOOST:
        from catboost import CatBoostClassifier

        params.setdefault("verbose", False)
        params.setdefault("allow_writing_files", False)
        params.setdefault("random_seed", seed)
        return CatBoostClassifier(**params)

    factories = {
        ClassicModels.LG_REGRESSION: LogisticRegression,
        ClassicModels.KNN: KNeighborsClassifier,
        ClassicModels.DECISION_TREE: DecisionTreeClassifier,
        ClassicModels.RANDOM_FOREST: RandomForestClassifier,
    }

    if model_name in (
        ClassicModels.LG_REGRESSION,
        ClassicModels.DECISION_TREE,
        ClassicModels.RANDOM_FOREST,
    ):
        params.setdefault("random_state", seed)
    if model_name == ClassicModels.LG_REGRESSION:
        params.setdefault("max_iter", 1000)

    return factories[model_name](**params)
