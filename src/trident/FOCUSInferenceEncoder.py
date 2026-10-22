"""Drop-in FOCUS patch encoder for TRIDENT.

Copy this file to TRIDENT's ``trident/patch_encoder_models`` package, then register
``"focus": FOCUSInferenceEncoder`` in ``encoder_registry`` in ``load.py``.
"""
import torch
from torchvision import transforms

from trident.patch_encoder_models.load import BasePatchEncoder


class FOCUSInferenceEncoder(BasePatchEncoder):
    """FOCUS frozen ViT-G/14 encoder for TRIDENT slide-level extraction."""
    def _build(self, input_size=224, lora_alpha=None):
        if input_size not in (224, 448, 896):
            raise ValueError("input_size must be 224, 448, or 896")
        self.enc_name = "focus"
        weights_path = self._get_weights_path()
        model = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vitg14_reg", pretrained=False,
            no_embed_class=True,
        )
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        state = state.get("teacher", state.get("state_dict", state))
        normalized = {}
        for key, value in state.items():
            while key.startswith("module.") or key.startswith("backbone."):
                key = key.split(".", 1)[1]
            if not key.startswith(("dino_head.", "ibot_head.")):
                normalized[key] = value
        adapters = [key[:-14] for key in normalized if key.endswith(".lora_A.weight")]
        if adapters and lora_alpha is None:
            raise ValueError("Unmerged LoRA weights require lora_alpha")
        for prefix in adapters:
            if not prefix.endswith(".attn.qkv"):
                raise ValueError("FOCUS LoRA adapters must target QKV projections")
            a, b = normalized.pop(prefix + ".lora_A.weight"), normalized.pop(prefix + ".lora_B.weight")
            base = normalized.pop(prefix + ".base.weight")
            normalized[prefix + ".weight"] = base + (b @ a).to(base.dtype) * (lora_alpha / a.size(0))
            if prefix + ".base.bias" in normalized:
                normalized[prefix + ".bias"] = normalized.pop(prefix + ".base.bias")
        model.load_state_dict(normalized, strict=True)
        transform = transforms.Compose([
            transforms.Resize(input_size), transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        return model, transform, torch.float16

    def forward(self, images):
        return self.model.forward_features(images)["x_norm_clstoken"]
