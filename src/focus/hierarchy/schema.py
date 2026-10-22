from __future__ import annotations

from typing import Dict, List


MODEL_CLASS_NAMES: Dict[str, List[str]] = {
    "model1": ["brain_tissue", "tumor"],
    "model2": ["metastasis", "other_tumor"],
    "model3": ["neuroepithelial_tumor", "non_neuroepithelial_tumor"],
    "model4": ["glioma_or_glioneuronal_tumor", "embryonal_tumor", "ependymoma"],
    "model5": ["glioma", "glioneuronal_tumor"],
    "model6": ["meningioma", "other_non_neuroepithelial_tumor"],
    "model7": ["pitnet", "sft_mesenchymal_tumor", "lymphoma", "craniopharyngioma", "schwannoma"],
    "model8": ["diffuse_glioma", "circumscribed_glioma"],
    "model9": ["A", "O", "GBM", "DHG", "DMG"],
    "model10": ["PA", "PXA"],
}

NODE_DISPLAY_NAMES: Dict[str, str] = {
    "brain_tissue": "Non-neoplastic brain tissue",
    "tumor": "Tumour",
    "primary_tumor": "Primary CNS tumour",
    "metastasis": "Metastasis",
    "other_tumor": "Other CNS tumours",
    "neuroepithelial_tumor": "Neuroepithelial tumour",
    "non_neuroepithelial_tumor": "Non-neuroepithelial tumour",
    "other_neuroepithelial_tumor": "Other neuroepithelial tumour",
    "other_non_neuroepithelial_tumor": "Other non-neuroepithelial tumours",
    "meningioma": "Meningioma",
    "pitnet": "Pituitary neuroendocrine tumour (PitNET)",
    "sft_mesenchymal_tumor": "SFT/mesenchymal tumour",
    "lymphoma": "Lymphoma",
    "craniopharyngioma": "Craniopharyngioma",
    "schwannoma": "Schwannoma",
    "glioma": "Glioma",
    "glioma_or_glioneuronal_tumor": "Glioma or glioneuronal tumour",
    "glioneuronal_tumor": "Glioneuronal tumour",
    "embryonal_tumor": "Embryonal tumour",
    "ependymoma": "Ependymoma",
    "diffuse_glioma": "Diffuse glioma",
    "circumscribed_glioma": "Circumscribed glioma",
    "A": "Astrocytoma, IDH-mutant",
    "O": "Oligodendroglioma, IDH-mutant and 1p/19q-codeleted",
    "GBM": "Glioblastoma, IDH-wildtype",
    "DHG": "Diffuse hemispheric glioma, H3 G34-mutant",
    "DMG": "Diffuse midline glioma, H3 K27-altered",
    "PA": "Pilocytic astrocytoma",
    "PXA": "Pleomorphic xanthoastrocytoma"
}

DISPLAY_TO_NODE: Dict[str, str] = {value: key for key, value in NODE_DISPLAY_NAMES.items()}

REQUIRED_MODELS: List[str] = [f"model{i}" for i in range(1, 11)]


def display_name(node_id: str) -> str:
    return NODE_DISPLAY_NAMES.get(node_id, node_id)


def normalize_node(token: str) -> str:
    token = str(token).strip()
    aliases = {"pituitary_adenoma": "pitnet", "mesenchymal_tumor": "sft_mesenchymal_tumor"}
    return aliases.get(token, DISPLAY_TO_NODE.get(token, token))


def format_path(path: List[str], sep: str = " > ", display: bool = True) -> str:
    values = [display_name(node_id) for node_id in path] if display else path
    return sep.join(values)
