"""Usage: python -m scripts.train_deeplob --horizon 10   (add --smoke for a quick check)"""
import argparse

import torch
from torch.utils.data import DataLoader, Subset

from lob.data import FI2010Loader, HORIZONS
from lob.deep.dataset import LOBDataset, Normalizer
from lob.deep.deeplob import DeepLOB
from lob.deep.trainer import Trainer
from lob.evaluation import Evaluator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--horizon", type=int, default=10, choices=HORIZONS)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loader = FI2010Loader(args.data_dir, args.horizon)
    train, val = loader.train().split_tail(0.2, gap=args.horizon)
    norm = Normalizer().fit(train)
    sets = [LOBDataset(d, norm) for d in (train, val, loader.test())]
    if args.smoke:
        args.epochs = 1
        sets = [Subset(s, range(0, len(s), len(s) // 640)) for s in sets]
    train_dl, val_dl, test_dl = [
        DataLoader(s, batch_size=args.batch_size, shuffle=(i == 0))
        for i, s in enumerate(sets)]

    model = DeepLOB()
    print(f"device: {device}, parameters: {sum(q.numel() for q in model.parameters())}")
    trainer = Trainer(
        model, torch.optim.Adam(model.parameters(), lr=args.lr, eps=1.0),  # as in the paper
        device, f"results/deeplob_k{args.horizon}_seed{args.seed}.pt")
    trainer.fit(train_dl, val_dl, args.epochs)

    y_true, y_pred = trainer.predict(test_dl)
    evaluator = Evaluator()
    print({k: round(float(v), 4) for k, v in evaluator.evaluate(y_true, y_pred).items()})
    print(evaluator.confusion(y_true, y_pred))


if __name__ == "__main__":
    main()
