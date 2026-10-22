"""Connect independently trained node classifiers to the original routing rules."""
from dataclasses import asdict
from pathlib import Path

import torch

from .schema import MODEL_CLASS_NAMES
from .router import HierarchicalRouter
from ..mil.engine import load_model, forward_bag, probabilities


class HierarchicalPredictor:
    def __init__(self, config, root=".", device="cpu"):
        self.device = device
        self.router = HierarchicalRouter(config.get("thresholds"),
                                         config.get("strategy", "path_probability"),
                                         config.get("entry_mode", "primary_only"))
        self.models = {}
        first = 1 if self.router.entry_mode == "full" else 3
        for index in range(first, 11):
            name = f"model{index}"
            model, model_config = load_model(Path(root) / config["checkpoints"][name], device)
            if model_config["n_classes"] != len(MODEL_CLASS_NAMES[name]):
                raise ValueError(f"Wrong class count for {name}")
            self.models[name] = model, model_config
            if model_config["n_classes"] == 2 and name not in self.router.thresholds:
                threshold = getattr(model, "decision_threshold", 0.5)
                if threshold is None and self.router.strategy == "hard":
                    raise ValueError(f"No validation threshold for {name}; specify one explicitly")
                if threshold is not None:
                    self.router.thresholds[name] = threshold

    @torch.inference_mode()
    def predict(self, features):
        def node(name):
            model, config = self.models[name]
            logits = forward_bag(model, config, features, self.device)
            probs = probabilities(logits, config["n_classes"])[0].cpu().tolist()
            if not all(0 <= value <= 1 for value in probs):
                raise ValueError("Node produced invalid probabilities")
            prediction = max(range(len(probs)), key=probs.__getitem__)
            if len(probs) == 2 and self.router.strategy == "hard":
                prediction = int(probs[1] >= self.router.threshold(name))
            return {"probs": probs, "prob_class_1": probs[1],
                    "pred_node_id": MODEL_CLASS_NAMES[name][prediction]}
        return asdict(self.router.route(node))
