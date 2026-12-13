"""Usage: python -m scripts.run_baselines --horizon 10"""
import argparse
from pathlib import Path

from lob.data import FI2010Loader, HORIZONS
from lob.evaluation import Evaluator
from lob.experiment import Experiment
from lob.features import WindowFeatures
from lob.models import LogisticBaseline, MajorityBaseline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--horizon", type=int, default=10, choices=HORIZONS)
    args = parser.parse_args()

    experiment = Experiment(
        FI2010Loader(args.data_dir, args.horizon), WindowFeatures(),
        [MajorityBaseline(), LogisticBaseline()], Evaluator())
    table = experiment.run(args.horizon)

    print("\n" + table.round(4).to_string(index=False))
    Path("results").mkdir(exist_ok=True)
    table.to_csv(f"results/baselines_k{args.horizon}.csv", index=False)


if __name__ == "__main__":
    main()
