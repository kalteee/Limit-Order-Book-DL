"""Training loop with early stopping on validation accuracy."""
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Trainer:
    def __init__(self, model, optimizer, device, checkpoint, patience=20):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.checkpoint = Path(checkpoint)
        self.patience = patience
        self.loss_fn = nn.CrossEntropyLoss()

    def fit(self, train_loader, val_loader, epochs):
        best, waited = -1.0, 0
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        for epoch in range(1, epochs + 1):
            self.model.train()
            total = 0.0
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                loss = self.loss_fn(self.model(x), y)
                loss.backward()
                self.optimizer.step()
                total += loss.item() * len(y)
            y_true, y_pred = self.predict(val_loader)
            acc = float((y_true == y_pred).mean())
            print(f"epoch {epoch}: train loss {total / len(train_loader.dataset):.4f}"
                  f"  val accuracy {acc:.4f}", flush=True)
            if acc > best:
                best, waited = acc, 0
                torch.save(self.model.state_dict(), self.checkpoint)
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.model.load_state_dict(
            torch.load(self.checkpoint, map_location=self.device))

    @torch.no_grad()
    def predict(self, loader):
        """Returns (true, predicted) labels in {-1, 0, 1}."""
        self.model.eval()
        true, pred = [], []
        for x, y in loader:
            pred.append(self.model(x.to(self.device)).argmax(1).cpu().numpy())
            true.append(y.numpy())
        return np.concatenate(true) - 1, np.concatenate(pred) - 1
