from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    def __init__(self, in_features, out_features=1, hidden=(128, 64), p_drop=0.3):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(p_drop),
            ]
            prev = h
        layers += [nn.Linear(prev, out_features)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@dataclass(kw_only=True, repr=False, eq=False)
class TorchClassifier(ClassifierMixin, BaseEstimator):
    """Бинарная классификация с одним логитом на объект."""

    model_class: type[nn.Module]
    model_params: dict = field(default_factory=dict)
    epochs: int
    batch_size: int
    learning_rate: float
    random_state: int

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float32)
        self.classes_, labels = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("Для бинарной классификации нужны два класса.")
        self._train(X, labels)
        return self

    def _train(self, X, y):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(self.random_state)

        self.model_ = self.model_class(
            in_features=X.shape[1],
            **self.model_params,
        )
        self.model_.to(device)

        X = torch.tensor(X, dtype=torch.float32).to(device=device)
        y = torch.tensor(y, dtype=torch.float32).to(device=device)

        dataset = TensorDataset(X, y.reshape(-1, 1))
        # BatchNorm1d требует минимум два объекта в обучающем пакете.
        has_batch_norm = any(
            isinstance(layer, nn.BatchNorm1d) for layer in self.model_.modules()
        )
        if has_batch_norm and (len(dataset) < 2 or self.batch_size < 2):
            raise ValueError("Для MLP нужны минимум два объекта и batch_size >= 2.")
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=has_batch_norm and len(dataset) % self.batch_size == 1,
            generator=torch.Generator().manual_seed(self.random_state),
        )
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-4,
        )

        loss_fn = nn.BCEWithLogitsLoss()
        for _ in range(self.epochs):
            self.model_.train()

            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                outputs = self.model_(X_batch)
                if outputs.shape != y_batch.shape:
                    raise ValueError(
                        "Ожидается один выход сети на объект (out_features=1)."
                    )
                loss = loss_fn(outputs, y_batch)
                loss.backward()
                optimizer.step()

        # Сохранённый pipeline можно загрузить и в окружении без CUDA.
        self.model_.cpu().eval()

    @torch.no_grad()
    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        X = validate_data(self, X, dtype=np.float32, reset=False)
        self.model_.eval()
        logits = self.model_(torch.tensor(X, dtype=torch.float32))
        probabilities = torch.sigmoid(logits).numpy().ravel()
        return np.column_stack((1 - probabilities, probabilities))

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
