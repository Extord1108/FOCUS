"""Manuscript task definitions; integer class order is explicit and fixed."""
from .hierarchy.schema import MODEL_CLASS_NAMES

DIAGNOSTIC_TASKS = {**MODEL_CLASS_NAMES,
    "lymphoma_differentiation": ["glioma_or_metastasis_or_embryonal_tumour", "lymphoma"]}

BIOMARKER_TASKS = {
    "atrx": ["unaltered", "altered"],
    "1p19q": ["non_codeleted", "codeleted"],
    "h3_k27": ["unaltered", "altered"],
    "h3_g34": ["wildtype", "mutant"],
    "braf": ["wildtype", "mutant"],
    "cdkn2ab": ["retained", "deleted"],
    "tp53": ["wildtype", "mutant"],
    "idh1_idh2": ["wildtype", "mutant"],
    "mgmt": ["unmethylated", "methylated"],
    "chr7_gain_chr10_loss": ["negative", "positive"],
    "egfr": ["non_amplified", "amplified"],
    "tert": ["wildtype", "mutant"],
}
