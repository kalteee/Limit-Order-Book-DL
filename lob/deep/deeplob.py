"""DeepLOB (Zhang, Zohren, Roberts, arXiv:1808.03668)."""
import torch
from torch import nn


def conv(c_in, c_out, kernel, stride=1, padding=0):
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel, stride, padding),
                         nn.LeakyReLU(0.01))


def block(c_in, last_kernel, last_stride):
    """One spatial convolution followed by two temporal (4x1) ones."""
    return nn.Sequential(
        conv(c_in, 16, last_kernel, last_stride),
        conv(16, 16, (4, 1), padding="same"),
        conv(16, 16, (4, 1), padding="same"))


class Inception(nn.Module):
    def __init__(self, c_in=16, c=32):
        super().__init__()
        self.short = nn.Sequential(conv(c_in, c, 1), conv(c, c, (3, 1), padding="same"))
        self.long = nn.Sequential(conv(c_in, c, 1), conv(c, c, (5, 1), padding="same"))
        self.pool = nn.Sequential(nn.MaxPool2d((3, 1), 1, (1, 0)), conv(c_in, c, 1))

    def forward(self, x):
        return torch.cat([self.short(x), self.long(x), self.pool(x)], dim=1)


class DeepLOBEncoder(nn.Module):
    """CNN + Inception: (B, 1, T, 40) -> (B, T, 96). Reusable with a Transformer."""
    out_features = 96

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            block(1, (1, 2), (1, 2)),    # price with volume
            block(16, (1, 2), (1, 2)),   # ask with bid
            block(16, (1, 10), 1),       # all levels
            Inception())

    def forward(self, x):
        return self.net(x).squeeze(-1).transpose(1, 2)


class DeepLOB(nn.Module):
    def __init__(self, hidden: int = 64, classes: int = 3):
        super().__init__()
        self.encoder = DeepLOBEncoder()
        self.lstm = nn.LSTM(self.encoder.out_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, classes)

    def forward(self, x):
        out, _ = self.lstm(self.encoder(x))
        return self.head(out[:, -1])  # logits; softmax is inside the loss
