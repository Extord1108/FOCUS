"""Extract FOCUS embeddings from a directory of square image patches."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from focus.encoders.encoder import DinoV2InferenceEncoder
from focus.encoders.extract import PatchImages, run_patch_feature_extraction_job


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--input-size", type=int, choices=(224, 448, 896), default=224)
    parser.add_argument("--lora-alpha", type=float)
    args = parser.parse_args()
    encoder = DinoV2InferenceEncoder(args.checkpoint, input_size=args.input_size, lora_alpha=args.lora_alpha)
    patches = PatchImages(args.patch_dir, encoder.eval_transforms)
    run_patch_feature_extraction_job(patches, encoder, args.output, args.device, args.batch_size)


if __name__ == "__main__":
    main()
