"""Explicit feature manifests; no cohort-specific path or label inference."""
import csv
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def read_features(path):
    path = Path(path)
    if path.suffix.lower() in {".h5", ".hdf5"}:
        with h5py.File(path, "r") as handle:
            if not handle.attrs.get("complete", True):
                raise ValueError("Incomplete feature extraction")
            features = torch.from_numpy(np.asarray(handle["features"]))
    elif path.suffix.lower() == ".pt":
        features = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(features, dict):
            features = features["features"]
    else:
        raise ValueError("Feature files must be HDF5 or tensor-only .pt files")
    features = torch.as_tensor(features, dtype=torch.float32)
    if features.ndim == 1:
        features = features.unsqueeze(0)
    if features.ndim != 2 or min(features.shape) < 1 or not torch.isfinite(features).all():
        raise ValueError("Features must be a finite, nonempty (patches, dimension) tensor")
    return features


class FeatureBags(Dataset):
    """CSV columns: sample_id, features and label."""
    def __init__(self, manifest, n_classes, require_labels=True):
        self.root = Path(manifest).resolve().parent
        with open(manifest, newline="", encoding="utf-8") as handle:
            self.rows = list(csv.DictReader(handle))
        if not self.rows:
            raise ValueError("Empty manifest")
        ids = set()
        for row in self.rows:
            if not row.get("sample_id") or row["sample_id"] in ids or not row.get("features"):
                raise ValueError("Each row needs a unique sample_id and a feature path")
            ids.add(row["sample_id"])
            if require_labels or row.get("label"):
                if not 0 <= int(row["label"]) < n_classes:
                    raise ValueError("Labels must be integers in [0, n_classes)")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        features = read_features(self.root / row["features"])
        label = int(row["label"]) if row.get("label") else None
        return features, label
