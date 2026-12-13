"""Hand-crafted features for the non-deep baselines."""
import numpy as np

from .data import LOBData


class WindowFeatures:
    """Summarises the window ending at time t using only past information."""

    def __init__(self, window: int = 100, lags=(1, 10, 50, 99)):
        if max(lags) >= window:
            raise ValueError("every lag must be shorter than the window")
        self.window = window
        self.lags = lags

    def indices(self, data: LOBData) -> np.ndarray:
        """Time steps that have a full window inside their segment."""
        return np.concatenate(
            [np.arange(a + self.window - 1, b) for a, b in data.segments])

    def transform(self, data: LOBData):
        t = self.indices(data)
        mid = data.mid
        snap = data.book[t].copy()
        snap[:, 0::2] -= mid[t, None]  # prices relative to the current mid-price
        ask_v, bid_v = data.book[t, 1::4], data.book[t, 3::4]
        imbalance = (bid_v - ask_v) / (bid_v + ask_v + 1e-12)
        momentum = np.column_stack([mid[t] - mid[t - h] for h in self.lags])
        return np.hstack([snap, imbalance, momentum]), data.labels[t]
