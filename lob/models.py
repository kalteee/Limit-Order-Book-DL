"""Baseline classifiers sharing one interface."""
from abc import ABC, abstractmethod

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Model(ABC):
    name: str

    @abstractmethod
    def fit(self, X, y): ...

    @abstractmethod
    def predict(self, X): ...


class SklearnModel(Model):
    def __init__(self, name, estimator):
        self.name = name
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator.fit(X, y)
        return self

    def predict(self, X):
        return self.estimator.predict(X)


class MajorityBaseline(SklearnModel):
    def __init__(self):
        super().__init__("majority", DummyClassifier(strategy="most_frequent"))


class LogisticBaseline(SklearnModel):
    def __init__(self, C: float = 1.0):
        super().__init__("logistic", make_pipeline(
            StandardScaler(),
            LogisticRegression(C=C, class_weight="balanced", max_iter=500)))
