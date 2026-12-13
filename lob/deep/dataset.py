"""PyTorch view of LOBData: windows are sliced on demand, not stored."""
import numpy as np
import torch
from torch.utils.data import Dataset

from ..data import LOBData


class Normalizer:
    """Per-column z-score, fitted on training data only."""

    def fit(self, data: LOBData):
        rows = np.concatenate([data.book[a:b] for a, b in data.segments])
        self.mean, self.std = rows.mean(0), rows.std(0) + 1e-12
        return self

    def __call__(self, book: np.ndarray) -> np.ndarray:
        return ((book - self.mean) / self.std).astype(np.float32)


class LOBDataset(Dataset):
    """Item: (window of shape (1, T, 40), class index 0/1/2 for -1/0/+1)."""

    def __init__(self, data: LOBData, normalizer: Normalizer, window: int = 100):
        self.window = window
        self.book = torch.from_numpy(normalizer(data.book))
        self.labels = torch.from_numpy(data.labels.astype(np.int64) + 1)
        self.times = np.concatenate(
            [np.arange(a + window - 1, b) for a, b in data.segments])

    def __len__(self):
        return len(self.times)

    def __getitem__(self, i):
        t = self.times[i]
        return self.book[t - self.window + 1:t + 1].unsqueeze(0), self.labels[t]
