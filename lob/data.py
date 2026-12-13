"""Loading of the FI-2010 limit order book benchmark."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HORIZONS = (10, 20, 30, 50, 100)
# FI-2010 codes: 1 = up, 2 = stationary, 3 = down  ->  +1, 0, -1
LABEL_MAP = np.array([0, 1, 0, -1], dtype=np.int8)


@dataclass
class LOBData:
    """Order book snapshots, one row per time step.

    Columns of `book`: (ask price, ask volume, bid price, bid volume) x 10 levels.
    `segments` are (start, end) ranges without large price breaks, so that
    windows never mix different stocks.
    """
    book: np.ndarray    # (N, 40)
    labels: np.ndarray  # (N,), values in {-1, 0, 1}
    segments: list

    @property
    def mid(self) -> np.ndarray:
        return (self.book[:, 0] + self.book[:, 2]) / 2

    def split_tail(self, fraction: float, gap: int):
        """Chronological split: the last `fraction` of every segment is held out.

        `gap` rows are dropped before the cut, so that training labels
        do not look into the held-out period.
        """
        head, tail = [], []
        for start, end in self.segments:
            cut = end - int((end - start) * fraction)
            head.append((start, max(start, cut - gap)))
            tail.append((cut, end))
        return (LOBData(self.book, self.labels, head),
                LOBData(self.book, self.labels, tail))


class FI2010Loader:
    """Reads the decimal-precision, no-auction files (first 7 days train, last 3 test)."""

    TRAIN_FILES = ("Train_Dst_NoAuction_DecPre_CF_7.txt",)
    TEST_FILES = tuple(f"Test_Dst_NoAuction_DecPre_CF_{i}.txt" for i in (7, 8, 9))

    def __init__(self, data_dir="data", horizon: int = 10, jump: float = 0.03):
        if horizon not in HORIZONS:
            raise ValueError(f"horizon must be one of {HORIZONS}")
        self.data_dir = Path(data_dir)
        self.label_row = 144 + HORIZONS.index(horizon)
        self.jump = jump

    def train(self) -> LOBData:
        return self._load(self.TRAIN_FILES)

    def test(self) -> LOBData:
        return self._load(self.TEST_FILES)

    def _read(self, path):
        """Parse line by line: the files are very wide (one column per time step)."""
        rows = []
        with open(path) as f:
            for i, line in enumerate(f):
                if i < 40 or i == self.label_row:
                    rows.append(np.fromstring(line, sep=" "))
        return np.array(rows[:40]).T, rows[40].astype(int)

    def _load(self, names) -> LOBData:
        books, labels, segments, offset = [], [], [], 0
        for name in names:
            book, codes = self._read(self.data_dir / name)
            y = LABEL_MAP[codes]
            mid = (book[:, 0] + book[:, 2]) / 2
            breaks = np.flatnonzero(np.abs(np.diff(mid)) / mid[:-1] > self.jump) + 1
            edges = [0, *breaks.tolist(), len(mid)]
            segments += [(offset + a, offset + b) for a, b in zip(edges, edges[1:])]
            books.append(book)
            labels.append(y)
            offset += len(mid)
        return LOBData(np.vstack(books), np.concatenate(labels), segments)
