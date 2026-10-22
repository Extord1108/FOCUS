"""Single-bag training, validation and portable MIL checkpoints."""
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .models import build_mil_model


def build_model(config):
    config = dict(config)
    name = config.pop("model_name")
    if config.get("n_classes", 0) < 2 or config.get("input_feature_dim", 0) < 1:
        raise ValueError("Specify n_classes >= 2 and input_feature_dim >= 1")
    return build_mil_model(name, **config)


def forward_bag(model, config, features, device, label=None):
    if features.shape[1] != config["input_feature_dim"]:
        raise ValueError("Feature dimension does not match the checkpoint")
    name = config["model_name"]
    inputs = [features.unsqueeze(0).to(device)]
    if label is not None and name == "clam":
        return model(*inputs, label=torch.tensor([label], device=device), instance_eval=True)
    return model(*inputs)


def bag_loss(logits, label, n_classes):
    if n_classes == 2:
        # A binary logit is a class-logit difference; CE([0, z], y) equals BCE(z, y).
        logits = torch.stack((torch.zeros_like(logits), logits), dim=-1)
    return F.cross_entropy(logits, torch.tensor([label], device=logits.device))


def probabilities(logits, n_classes):
    if n_classes == 2:
        positive = logits.sigmoid().reshape(-1)
        return torch.stack((1 - positive, positive), dim=-1)
    return logits.softmax(dim=-1)


def load_model(checkpoint, device="cpu"):
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model(bundle["model_config"])
    model.load_state_dict(bundle["state_dict"], strict=True)
    model.decision_threshold = bundle.get("decision_threshold", 0.5)
    return model.to(device).eval(), bundle["model_config"]


def train(train_data, val_data, config, output, device="cpu", epochs=20,
          learning_rate=2e-5, weight_decay=1e-5, accumulation_steps=16,
          patience=5, min_epochs=0, seed=0, clam_bag_weight=0.99,
          optimizer_name="adam", weighted_sampling=False):
    if min(epochs, accumulation_steps, patience) < 1 or learning_rate <= 0:
        raise ValueError("Training counts and learning rate must be positive")
    if not 0 <= clam_bag_weight <= 1:
        raise ValueError("clam_bag_weight must be in [0, 1]")
    # Refuse obvious split leakage; patient-level splitting remains caller-owned.
    train_ids = {r["sample_id"] for r in train_data.rows}
    val_ids = {r["sample_id"] for r in val_data.rows}
    train_paths = {(train_data.root / r["features"]).resolve() for r in train_data.rows}
    val_paths = {(val_data.root / r["features"]).resolve() for r in val_data.rows}
    if train_ids & val_ids or train_paths & val_paths:
        raise ValueError("Training and validation splits overlap")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = build_model(config).to(device)
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
    if optimizer_name not in optimizers:
        raise ValueError("optimizer_name must be adam, adamw or sgd")
    optimizer = optimizers[optimizer_name](model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    labels = torch.tensor([int(row["label"]) for row in train_data.rows])
    counts = torch.bincount(labels, minlength=config["n_classes"])
    sampling_weights = 1.0 / counts[labels].float()
    best, stale = math.inf, 0
    for epoch in range(epochs):
        model.train()
        order = (torch.multinomial(sampling_weights, len(train_data), replacement=True).tolist()
                 if weighted_sampling else torch.randperm(len(train_data)).tolist())
        train_total = 0.0
        for start in range(0, len(order), accumulation_steps):
            indices = order[start:start + accumulation_steps]
            optimizer.zero_grad(set_to_none=True)
            for index in indices:
                features, label = train_data[index]
                result = forward_bag(model, config, features, device, label)
                if isinstance(result, tuple):
                    logits, instance_loss = result
                    loss = clam_bag_weight * bag_loss(logits, label, config["n_classes"])
                    loss = loss + (1 - clam_bag_weight) * instance_loss
                else:
                    loss = bag_loss(result, label, config["n_classes"])
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                (loss / len(indices)).backward()
                train_total += loss.item()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            losses = [bag_loss(forward_bag(model, config, x, device), y, config["n_classes"]).item()
                      for x, y in val_data]
        val_loss = float(np.mean(losses))
        if not math.isfinite(val_loss):
            raise ValueError("Non-finite validation loss")
        print(f"epoch={epoch + 1} train_loss={train_total / len(train_data):.6f} val_loss={val_loss:.6f}")
        if val_loss < best:
            best, stale = val_loss, 0
            torch.save({"model_config": dict(config), "state_dict": model.state_dict(),
                        "epoch": epoch + 1, "validation_loss": best, "seed": seed,
                        "training_config": {"optimizer": optimizer_name, "learning_rate": learning_rate,
                                            "weight_decay": weight_decay, "epochs": epochs,
                                            "patience": patience, "min_epochs": min_epochs,
                                            "accumulation_steps": accumulation_steps,
                                            "weighted_sampling": weighted_sampling}}, output)
        else:
            stale += 1
        if epoch + 1 >= min_epochs and stale >= patience:
            break
    if config["n_classes"] == 2:
        best_model, best_config = load_model(output, device)
        records = predict(best_model, best_config, val_data, device)
        threshold = youden_threshold([r["label"] for r in records],
                                     [r["probabilities"][1] for r in records])
        bundle = torch.load(output, map_location="cpu", weights_only=True)
        bundle["decision_threshold"] = threshold
        bundle["threshold_source"] = "validation_youden" if threshold is not None else "unavailable_single_class"
        torch.save(bundle, output)
    return output


def youden_threshold(labels, scores):
    """Validation-only ROC Youden index; return None if a class is absent.

    Predictions use score >= threshold. Ties select the largest threshold,
    including the all-negative operating point immediately above max(score).
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.shape != scores.shape or not len(labels) or not np.isfinite(scores).all():
        raise ValueError("Finite scores and matching nonempty labels are required")
    if not np.isin(labels, [0, 1]).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Expected binary labels and probabilities")
    if len(np.unique(labels)) != 2:
        return None
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order]
    endpoints = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    tp = np.cumsum(sorted_labels)[endpoints]
    fp = (endpoints + 1) - tp
    indices = np.r_[0.0, tp / labels.sum() - fp / (len(labels) - labels.sum())]
    thresholds = np.r_[np.nextafter(scores.max(), np.inf), sorted_scores[endpoints]]
    return float(thresholds[int(np.argmax(indices))])


@torch.inference_mode()
def predict(model, config, dataset, device="cpu", threshold=None):
    model.eval()
    records = []
    for row, (features, label) in zip(dataset.rows, dataset):
        probs = probabilities(forward_bag(model, config, features, device), config["n_classes"])[0]
        binary_threshold = threshold if threshold is not None else getattr(model, "decision_threshold", 0.5)
        # Single-class validation cannot select a ROC threshold; keep that explicit.
        prediction = (None if binary_threshold is None else int(float(probs[1]) >= binary_threshold)) if config["n_classes"] == 2 else int(probs.argmax())
        records.append({"sample_id": row["sample_id"], "label": label,
                        "prediction": prediction, "probabilities": probs.cpu().tolist(),
                        "decision_threshold": binary_threshold if config["n_classes"] == 2 else None})
    return records
