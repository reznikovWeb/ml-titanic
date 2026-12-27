from typing import ClassVar, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted


class TitanicPreprocessor(TransformerMixin, BaseEstimator):
    """Подготовка числовых признаков с обучением статистик и категорий на train."""

    NUMERICAL_FEATURES: ClassVar[list[str]] = ["Age", "SibSp", "Parch", "Fare", "Fsize"]
    CATEGORICAL_FEATURES: ClassVar[list[str]] = [
        "Title",
        "Family_size",
        "Embarked",
        "Pclass",
        "Sex",
    ]

    def fit(self, X: pd.DataFrame, y=None):
        data = self._build_features(X)

        # Statistics
        age_mean = data["Age"].mean()
        fare_mean = data["Fare"].mean()
        if pd.isna(age_mean) or pd.isna(fare_mean):
            raise ValueError("Для fit нужны известные значения Age и Fare в train.")

        self.age_mean_ = age_mean
        self.age_by_title_ = data.groupby("Title")["Age"].mean()
        self.fare_mean_ = fare_mean

        data = self._fill_and_group_features(data)

        # Подготовка one hot encoder
        self.encoder_ = OneHotEncoder(
            handle_unknown="ignore",
            drop="first",
            sparse_output=False,
            dtype=np.int64,
        )
        self.encoder_.fit(data[self.CATEGORICAL_FEATURES])

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["age_mean_", "age_by_title_", "fare_mean_", "encoder_"])
        data = self._fill_and_group_features(self._build_features(X))

        # sparse_output=False гарантирует плотный массив.
        transformed_encoded_data = cast(
            NDArray[np.int64],
            self.encoder_.transform(data[self.CATEGORICAL_FEATURES]),
        )

        encoded = pd.DataFrame(
            transformed_encoded_data,
            columns=self.encoder_.get_feature_names_out(self.CATEGORICAL_FEATURES),
            index=data.index,
        )

        return pd.concat([data[self.NUMERICAL_FEATURES], encoded], axis=1)

    def _fill_and_group_features(self, data: pd.DataFrame) -> pd.DataFrame:
        age_by_title = data["Title"].map(self.age_by_title_)
        data["Age"] = data["Age"].fillna(age_by_title).fillna(self.age_mean_)
        data["Fare"] = data["Fare"].fillna(self.fare_mean_)
        data["Embarked"] = data["Embarked"].astype("string").fillna("S")

        # Возраст уже заполнен по исходным Title; теперь укрупняем категории.
        title_groups = {"Master": 0, "Miss": 1, "Ms": 1, "Mlle": 1, "Mrs": 1, "Mr": 2}
        data["Title"] = data["Title"].map(title_groups).fillna(3).astype(int)

        return data

    @staticmethod
    def _build_features(X: pd.DataFrame) -> pd.DataFrame:
        data = X.copy()

        # Например, "Braund, Mr. Owen Harris" -> "Mr".
        data["Title"] = (
            data["Name"]
            .str.split(",", regex=False)
            .str[-1]
            .str.split(".", regex=False)
            .str[0]
            .str.strip()
        )

        data["Fsize"] = data["SibSp"] + data["Parch"] + 1
        data["Family_size"] = (data["Fsize"] < 5).astype(int)

        return data
