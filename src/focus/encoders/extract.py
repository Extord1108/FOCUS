"""Extract ordered patch embeddings from a directory of image patches."""
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader


class PatchImages(Dataset):
    def __init__(self, directory, transform):
        self.paths = sorted(p for p in Path(directory).iterdir()
                            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
        if not self.paths:
            raise ValueError("No patch images found")
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            # The original transform expects square pathology patches.
            if image.width != image.height:
                raise ValueError("Patch images must be square")
            return self.transform(image.convert("RGB"))


@torch.inference_mode()
def run_patch_feature_extraction_job(dataset, encoder, output, device="cpu", batch_size=32):
    """Write features incrementally; never embed source names or absolute paths."""
    if batch_size < 1 or not len(dataset):
        raise ValueError("A positive batch size and nonempty dataset are required")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    encoder = encoder.to(device).eval()
    device = torch.device(device)
    try:
        # Exclusive creation avoids overwriting an existing feature bag.
        with h5py.File(output, "x") as handle:
            handle.attrs["complete"] = False
            offset = 0
            for images in DataLoader(dataset, batch_size=batch_size, shuffle=False):
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=device.type == "cuda"):
                    features = encoder(images.to(device)).float().cpu().numpy()
                if features.ndim != 2 or not np.isfinite(features).all():
                    raise ValueError("Encoder must produce finite (N, D) features")
                if offset == 0:
                    handle.create_dataset("features", (len(dataset), features.shape[1]), dtype="f4")
                handle["features"][offset:offset + len(features)] = features
                offset += len(features)
            handle.attrs["complete"] = True
    finally:
        pass
    return output
