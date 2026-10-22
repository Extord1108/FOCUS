"""Run a trained downstream MIL model on feature bags."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from focus.mil.data import FeatureBags
from focus.mil.engine import load_model, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    model, config = load_model(args.checkpoint, args.device)
    results = predict(model, config, FeatureBags(args.manifest, config["n_classes"], require_labels=False), args.device)
    with open(args.output, "x", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
