"""Ties loader, features, models and evaluation together."""
import pandas as pd


class Experiment:
    def __init__(self, loader, features, models, evaluator, val_fraction=0.2):
        self.loader = loader
        self.features = features
        self.models = models
        self.evaluator = evaluator
        self.val_fraction = val_fraction

    def run(self, horizon: int) -> pd.DataFrame:
        train, val = self.loader.train().split_tail(self.val_fraction, gap=horizon)
        splits = {"train": train, "val": val, "test": self.loader.test()}
        data = {k: self.features.transform(v) for k, v in splits.items()}

        rows = []
        for model in self.models:
            model.fit(*data["train"])
            for split in ("val", "test"):
                X, y = data[split]
                pred = model.predict(X)
                rows.append({"model": model.name, "split": split,
                             **self.evaluator.evaluate(y, pred)})
            print(f"\n{model.name}: test confusion matrix (rows = true -1, 0, 1)")
            print(self.evaluator.confusion(y, pred))
        return pd.DataFrame(rows)
