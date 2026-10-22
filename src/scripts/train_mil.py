"""Train one ABMIL, CLAM, DSMIL, or TransMIL downstream model."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from focus.mil.data import FeatureBags
from focus.mil.engine import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--validation-manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--weighted-sampling", action="store_true")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)
    train_data = FeatureBags(args.train_manifest, config["n_classes"])
    validation_data = FeatureBags(args.validation_manifest, config["n_classes"])
    train(train_data, validation_data, config, args.output, device=args.device,
          epochs=args.epochs, learning_rate=args.learning_rate,
          weight_decay=args.weight_decay, weighted_sampling=args.weighted_sampling)


if __name__ == "__main__":
    main()
