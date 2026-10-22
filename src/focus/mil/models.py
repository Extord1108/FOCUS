"""MIL aggregators evaluated for FOCUS downstream learning."""
import math
import torch
from torch import nn
from torch.nn import functional as F

MIL_MODEL_NAMES = ("abmil", "clam", "dsmil", "transmil")


def _binary_logits(logits, n_classes):
    return logits[:, 1] - logits[:, 0] if n_classes == 2 else logits


class GatedAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_branches=1, dropout=.25):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Dropout(dropout))
        self.u = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Sigmoid(), nn.Dropout(dropout))
        self.w = nn.Linear(hidden_dim, n_branches)

    def forward(self, x):
        return self.w(self.v(x) * self.u(x))


class abmil(nn.Module):
    def __init__(self, input_feature_dim=1024, embed_dim=512, hidden_dim=384, n_classes=2):
        super().__init__()
        self.n_classes = n_classes
        self.project = nn.Sequential(nn.Linear(input_feature_dim, embed_dim), nn.ReLU(), nn.Dropout(.10))
        self.attention = GatedAttention(embed_dim, hidden_dim)
        self.classifier = nn.Linear(embed_dim, 1 if n_classes == 2 else n_classes)

    def forward(self, features, return_raw_attention=False):
        features = self.project(features)
        raw = self.attention(features).transpose(1, 2)
        logits = self.classifier(torch.bmm(F.softmax(raw, 2), features).squeeze(1))
        if self.n_classes == 2: logits = logits.squeeze(1)
        return (logits, raw) if return_raw_attention else logits


class clam(nn.Module):
    """Single-branch CLAM (CLAM-SB) with top-k instance clustering."""
    def __init__(self, input_feature_dim=1024, embed_dim=512, hidden_dim=512, n_classes=2, k_sample=8, subtyping=False):
        super().__init__()
        if k_sample < 1: raise ValueError("k_sample must be positive")
        self.n_classes, self.k_sample, self.subtyping = n_classes, k_sample, subtyping
        self.project = nn.Sequential(nn.Linear(input_feature_dim, embed_dim), nn.ReLU(), nn.Dropout(.10))
        self.attention = GatedAttention(embed_dim, hidden_dim)
        self.classifier = nn.Linear(embed_dim, n_classes)
        self.instance_classifiers = nn.ModuleList(nn.Linear(embed_dim, 2) for _ in range(n_classes))

    def _instance_loss(self, attention, features, labels):
        losses = []
        for bag, label in enumerate(labels.long().view(-1)):
            for index, classifier in enumerate(self.instance_classifiers):
                scores = attention[bag, 0]
                if index == label.item():
                    if features.size(1) < 2: raise ValueError("CLAM requires at least two patches per bag")
                    k = min(self.k_sample, features.size(1) // 2)
                    positive = torch.topk(scores, k).indices
                    available = torch.ones(features.size(1), dtype=torch.bool, device=features.device)
                    available[positive] = False
                    negative = torch.topk(scores.masked_fill(~available, float("inf")), k, largest=False).indices
                    samples = torch.cat((positive, negative))
                    targets = torch.cat((torch.ones(k, device=features.device), torch.zeros(k, device=features.device))).long()
                elif self.subtyping:
                    k = min(self.k_sample, features.size(1)); samples = torch.topk(scores, k).indices
                    targets = torch.zeros(k, dtype=torch.long, device=features.device)
                else:
                    continue
                losses.append(F.cross_entropy(classifier(features[bag, samples]), targets))
        return torch.stack(losses).mean()

    def forward(self, features, label=None, instance_eval=False, return_raw_attention=False):
        features = self.project(features)
        raw = self.attention(features).transpose(1, 2)
        attention = F.softmax(raw, 2)
        logits = _binary_logits(self.classifier(torch.bmm(attention, features).squeeze(1)), self.n_classes)
        if instance_eval:
            if label is None: raise ValueError("CLAM instance evaluation requires labels")
            return logits, self._instance_loss(attention, features, label)
        return (logits, raw) if return_raw_attention else logits


class DSMILBagClassifier(nn.Module):
    def __init__(self, dim, n_classes, query_dim=128, dropout=0.):
        super().__init__()
        self.q = nn.Sequential(nn.Linear(dim, query_dim), nn.ReLU(), nn.Linear(query_dim, query_dim), nn.Tanh())
        self.v = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim), nn.ReLU()) if dropout else nn.Identity()
        self.classifier = nn.Conv1d(n_classes, n_classes, dim)

    def forward(self, features, instance_logits):
        values, queries, scale = self.v(features), self.q(features), self.q[-2].out_features ** .5
        logits, attentions = [], []
        for bag in range(features.size(0)):
            _, maximum = torch.sort(instance_logits[bag], 0, descending=True)
            critical = self.q(features[bag, maximum[0]])
            attention = F.softmax(queries[bag] @ critical.t() / scale, 0)
            bag_feature = attention.t() @ values[bag]
            logits.append(self.classifier(bag_feature.unsqueeze(0)).view(1, -1)); attentions.append(attention.t())
        return torch.cat(logits), attentions


class dsmil(nn.Module):
    def __init__(self, input_feature_dim=1024, embed_dim=512, n_classes=2, dropout=0.):
        super().__init__()
        self.n_classes = n_classes
        self.project = nn.Sequential(nn.Linear(input_feature_dim, embed_dim), nn.ReLU(), nn.Dropout(.10))
        self.instance_classifier = nn.Linear(embed_dim, n_classes)
        self.bag_classifier = DSMILBagClassifier(embed_dim, n_classes, dropout=dropout)

    def forward(self, features, return_raw_attention=False):
        features = self.project(features)
        logits, attentions = self.bag_classifier(features, self.instance_classifier(features))
        logits = _binary_logits(logits, self.n_classes)
        if return_raw_attention:
            maximum = max(x.size(1) for x in attentions)
            return logits, torch.stack([F.pad(x, (0, maximum - x.size(1))) for x in attentions])
        return logits


def _pinv(x, iterations=6):
    z = x.transpose(-1, -2) / (torch.max(torch.abs(x).sum(-1)) * torch.max(torch.abs(x).sum(-2)))
    eye = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    while eye.dim() < z.dim(): eye = eye.unsqueeze(0)
    for _ in range(iterations):
        xz = x @ z; z = .25 * z @ (13 * eye - xz @ (15 * eye - xz @ (7 * eye - xz)))
    return z


class NystromAttention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, landmarks=256, dropout=.1):
        super().__init__()
        self.heads, self.dim_head, self.landmarks, self.scale = heads, dim_head, landmarks, dim_head ** -.5
        self.qkv = nn.Linear(dim, 3 * heads * dim_head, bias=False)
        self.out = nn.Sequential(nn.Linear(heads * dim_head, dim), nn.Dropout(dropout))
        self.residual = nn.Conv2d(heads, heads, (33, 1), padding=(16, 0), groups=heads, bias=False)

    def forward(self, x):
        batch, original, _ = x.shape; padding = (-original) % self.landmarks
        if padding: x = torch.cat((x.new_zeros(batch, padding, x.size(-1)), x), 1)
        length, block = x.size(1), x.size(1) // self.landmarks
        q, k, v = self.qkv(x).chunk(3, -1)
        q, k, v = (y.view(batch, length, self.heads, self.dim_head).transpose(1, 2) for y in (q, k, v))
        q = q * self.scale
        ql = q.reshape(batch, self.heads, self.landmarks, block, self.dim_head).mean(3)
        kl = k.reshape(batch, self.heads, self.landmarks, block, self.dim_head).mean(3)
        a1 = (q @ kl.transpose(-1, -2)).softmax(-1)
        a2 = _pinv((ql @ kl.transpose(-1, -2)).softmax(-1))
        a3 = (ql @ k.transpose(-1, -2)).softmax(-1)
        output = a1 @ a2 @ (a3 @ v) + self.residual(v)
        return self.out(output.transpose(1, 2).reshape(batch, length, -1))[:, -original:]


class PPEG(nn.Module):
    """Pyramid positional encoding generator used by TransMIL."""
    def __init__(self, dim):
        super().__init__()
        self.proj7 = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
        self.proj5 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.proj3 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, tokens, side):
        cls, patches = tokens[:, :1], tokens[:, 1:]
        patches = patches.transpose(1, 2).reshape(tokens.size(0), tokens.size(-1), side, side)
        patches = patches + self.proj7(patches) + self.proj5(patches) + self.proj3(patches)
        return torch.cat((cls, patches.flatten(2).transpose(1, 2)), 1)


class transmil(nn.Module):
    """TransMIL with Nyström attention."""
    def __init__(self, input_feature_dim=1024, embed_dim=512, n_classes=2, num_heads=8, num_layers=2, dropout=.10):
        super().__init__()
        self.n_classes = n_classes
        self.project = nn.Sequential(nn.Linear(input_feature_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.layers = nn.ModuleList(NystromAttention(embed_dim, num_heads, embed_dim // num_heads) for _ in range(num_layers))
        self.positional_encoding = PPEG(embed_dim)
        self.norm = nn.LayerNorm(embed_dim); self.classifier = nn.Linear(embed_dim, 1 if n_classes == 2 else n_classes)

    def forward(self, features, return_raw_attention=False):
        features = self.project(features); side = math.ceil(math.sqrt(features.size(1)))
        if (padding := side * side - features.size(1)): features = torch.cat((features, features[:, :padding]), 1)
        features = torch.cat((self.cls_token.expand(features.size(0), -1, -1), features), 1)
        for index, layer in enumerate(self.layers):
            features = features + layer(F.layer_norm(features, (features.size(-1),)))
            if index == 0: features = self.positional_encoding(features, side)
        logits = self.classifier(self.norm(features)[:, 0])
        if self.n_classes == 2: logits = logits.squeeze(1)
        return (logits, None) if return_raw_attention else logits


def build_mil_model(model_name, input_feature_dim, n_classes, **kwargs):
    models = {"abmil": abmil, "clam": clam, "dsmil": dsmil, "transmil": transmil}
    try: return models[model_name.lower()](input_feature_dim=input_feature_dim, n_classes=n_classes, **kwargs)
    except KeyError as error: raise ValueError(f"Unsupported MIL model: {model_name}. Choose from: {', '.join(MIL_MODEL_NAMES)}") from error
