"""Frozen DINOv2 teacher with explicit, portable checkpoint configuration."""
import torch
from torch import nn
from torchvision import transforms

from .dinov2.vision_transformer import DinoVisionTransformer


def build_backbone(config=None):
    # Matches the source ViT-g/14 register-token inference constructor.
    options = dict(img_size=224, patch_size=14, embed_dim=1536, depth=40,
                   num_heads=24, mlp_ratio=4, init_values=1.0,
                   ffn_layer="swiglufused", block_chunks=0,
                   num_register_tokens=4, no_embed_class=True,
                   interpolate_antialias=True, interpolate_offset=0.0)
    options.update(config or {})
    return DinoVisionTransformer(**options)


def load_backbone(model, checkpoint, lora_alpha=None):
    """Accept a teacher checkpoint or bare backbone state; reject partial loads."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("teacher", state.get("state_dict", state))
    normalized = {}
    for key, value in state.items():
        while key.startswith("module.") or key.startswith("backbone."):
            key = key.split(".", 1)[1]
        # Self-supervised heads are not part of the inference backbone.
        if key.startswith(("dino_head.", "ibot_head.")):
            continue
        if key in normalized:
            raise ValueError(f"Duplicate normalized checkpoint key: {key}")
        normalized[key] = value
    adapters = [key[:-len(".lora_A.weight")] for key in normalized if key.endswith(".lora_A.weight")]
    if adapters and (lora_alpha is None or not torch.isfinite(torch.tensor(lora_alpha))):
        raise ValueError("Unmerged LoRA weights require an explicit finite lora_alpha from training")
    for prefix in adapters:
        if not prefix.endswith(".attn.qkv"):
            raise ValueError("FOCUS adapters must target QKV projections")
        a = normalized.pop(prefix + ".lora_A.weight")
        b = normalized.pop(prefix + ".lora_B.weight")
        base = normalized.pop(prefix + ".base.weight")
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] < 1 or b.shape[1] != a.shape[0]:
            raise ValueError("Invalid LoRA factor shapes")
        if prefix + ".weight" in normalized:
            raise ValueError("Checkpoint mixes merged and unmerged weights")
        delta = b.float() @ a.float()
        if delta.shape != base.shape:
            raise ValueError("LoRA update does not match the base projection")
        normalized[prefix + ".weight"] = (base.float() + delta * (lora_alpha / a.shape[0])).to(base.dtype)
        if prefix + ".base.bias" in normalized:
            normalized[prefix + ".bias"] = normalized.pop(prefix + ".base.bias")
    model.load_state_dict(normalized, strict=True)


class DinoV2InferenceEncoder(nn.Module):
    def __init__(self, checkpoint, backbone_config=None, intermediate_layer=None,
                 twin_checkpoint=None, twin_config=None, input_size=224,
                 lora_alpha=None, twin_lora_alpha=None):
        super().__init__()
        self.model = build_backbone(backbone_config)
        load_backbone(self.model, checkpoint, lora_alpha=lora_alpha)
        self.intermediate_layer = intermediate_layer
        if intermediate_layer is not None and not 1 <= intermediate_layer <= self.model.n_blocks:
            raise ValueError("intermediate_layer must be between 1 and backbone depth")
        if intermediate_layer is not None and twin_checkpoint is not None:
            raise ValueError("Choose intermediate CLS concatenation or twin features")
        self.twin_model = None
        if twin_checkpoint is not None:
            # Source twin encoder is ViT-H/14 with four registers.
            options = dict(embed_dim=1280, depth=32, num_heads=16,
                           no_embed_class=False, act_layer=nn.SiLU)
            options.update(twin_config or {})
            self.twin_model = build_backbone(options)
            load_backbone(self.twin_model, twin_checkpoint, lora_alpha=twin_lora_alpha)
        if input_size not in {224, 448, 896}:
            raise ValueError("input_size must be 224, 448 or 896")
        self.eval_transforms = transforms.Compose([
            transforms.Resize(input_size), transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.enc_name = "focus"
        self.precision = torch.float16
        self.requires_grad_(False)
        self.eval()

    def forward(self, images):
        cls = self.model.forward_features(images)["x_norm_clstoken"]
        if self.intermediate_layer is not None:
            # Preserve source semantics: first CLS among the final n layers.
            _, intermediate = self.model.get_intermediate_layers(
                images, n=self.intermediate_layer, norm=True, return_class_token=True)[0]
            cls = torch.cat((cls, intermediate), dim=-1)
        elif self.twin_model is not None:
            patches = self.twin_model.forward_features(images)["x_norm_patchtokens"]
            cls = torch.cat((cls, patches.mean(1)), dim=-1)
        return cls
