"""Metrics shared by all models, including the later deep ones."""
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

CLASSES = (-1, 0, 1)


class Evaluator:
    def evaluate(self, y_true, y_pred) -> dict:
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
        return {"accuracy": accuracy_score(y_true, y_pred),
                "precision": p, "recall": r, "macro_f1": f1}

    def confusion(self, y_true, y_pred):
        return confusion_matrix(y_true, y_pred, labels=CLASSES)
