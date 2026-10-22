# FOCUS: A Subspecialty Foundation Model for Intraoperative Central Nervous System Pathology

[[Paper](https://arxiv.org/abs/2610.1691)]

## Overview

FOCUS is a pathology foundation model for intraoperative frozen-section pathology of the central nervous system (CNS).

<p align="center">
  <img src="assets/overview.png" alt="FOCUS overview" width="100%">
</p>


## Features

- **Frozen-section CNS specialization.** FOCUS adapts H-Optimus-1 to frozen-section morphology and CNS pathology using LoRA within a DINOv2 teacher–student framework, pretrained on 27,930 frozen-section whole-slide images.

- **Diagnostic and biomarker-prediction tasks.** The paper evaluates 11 diagnostic tasks and 12 biomarker-prediction tasks using frozen FOCUS patch embeddings with MIL aggregation.

- **Hierarchical diagnosis.** Ten diagnostic classifiers form a WHO-aligned, four-level hierarchy spanning non-neoplastic tissue, tumour lineage, tumour family, and tumour subtype.

- **Pathologist–AI collaboration.** The study evaluates FOCUS assistance in paired reader studies for hierarchical CNS diagnosis and lymphoma differentiation.

## Repository contents

```text
FOCUS/
├── assets/
│   └── overview.png
├── tutorials/
│   ├── 01_feature_extraction.ipynb
│   ├── 02_mil_training.ipynb
│   └── 03_hierarchical_inference.ipynb
└── src/
    ├── configs/
    ├── focus/
    │   ├── encoders/
    │   ├── hierarchy/
    │   └── mil/
    ├── scripts/
    │   ├── extract_patch_features.py
    │   ├── train_mil.py
    │   └── predict_mil.py
    └── trident/
        └── FOCUSInferenceEncoder.py
```

This release contains basic downstream scripts only. It does not include pretraining, HCDC data curation, FAMV augmentation, datasets, trained weights, statistical analysis, attention-map generation, or reader-study software.

## Patch-level feature extraction

`src/scripts/extract_patch_features.py` extracts FOCUS embeddings from a directory of square image patches. Patches are processed in filename order and written to an HDF5 file with a `features[N, D]` dataset.

```bash
PYTHONPATH=src python src/scripts/extract_patch_features.py \
  --patch-dir inputs/sample_001_patches \
  --checkpoint weights/focus_teacher.pt \
  --output outputs/sample_001.h5 \
  --input-size 224 --device cuda
```

The supported input sizes are 224, 448, and 896. The script applies resize, tensor conversion, and ImageNet normalization. Use adapted FOCUS teacher weights. For an unmerged LoRA checkpoint, provide the training-time `--lora-alpha`; merged checkpoints require no LoRA argument.

## Slide-level feature extraction with TRIDENT

Slide-level feature extraction is provided through [TRIDENT](https://github.com/mahmoodlab/TRIDENT). This repository includes a TRIDENT-compatible `FOCUSInferenceEncoder` class in [src/trident/FOCUSInferenceEncoder.py](src/trident/FOCUSInferenceEncoder.py).

To register it:

1. Copy `FOCUSInferenceEncoder.py` into `trident/patch_encoder_models/` in a local TRIDENT checkout.
2. Import `FOCUSInferenceEncoder` in `trident/patch_encoder_models/load.py`.
3. Add `"focus": FOCUSInferenceEncoder` to `encoder_registry` in the same file.
4. Make the FOCUS checkpoint available through TRIDENT's normal `weights_path` mechanism, then call TRIDENT's patch or slide feature-extraction workflow with `encoder_factory("focus", ...)`.

The class returns the normalized CLS token produced by the FOCUS ViT-G/14 encoder. It supports the same 224, 448, and 896 input sizes. TRIDENT remains responsible for WSI opening, tissue coordinates, patch generation, batching, and output management.

## Downstream learning

The release retains the four MIL aggregators compared in the paper:

| Name | Configuration value |
| --- | --- |
| ABMIL | `abmil` |
| CLAM | `clam` |
| DSMIL | `dsmil` |
| TransMIL | `transmil` |

The default [configuration](src/configs/mil.json) selects DSMIL. A feature manifest uses relative paths to feature bags:

```csv
sample_id,features,label
sample_001,features/sample_001.h5,0
sample_002,features/sample_002.pt,1
```

```bash
PYTHONPATH=src python src/scripts/train_mil.py \
  --train-manifest inputs/train.csv \
  --validation-manifest inputs/validation.csv \
  --config src/configs/mil.json \
  --output weights/task.pt --device cuda

PYTHONPATH=src python src/scripts/predict_mil.py \
  --checkpoint weights/task.pt \
  --manifest inputs/test.csv \
  --output outputs/predictions.json --device cuda
```

The downstream setting reported in the paper uses DSMIL, Adam, a learning rate of `2e-5`, weight decay of `1e-5`, up to 20 epochs, and early stopping with patience 5. Binary thresholds are selected by the Youden index on the validation split and stored in the checkpoint. Keep all slides from a patient in one data split.

## Hierarchical diagnosis

[src/focus/hierarchy/schema.py](src/focus/hierarchy/schema.py) defines the fixed class order for the ten classifiers. It covers the four reporting levels described in the paper and retains the separate lymphoma differential as an independent diagnostic task in [src/focus/tasks.py](src/focus/tasks.py).

The original source contains hard routing and maximum path-probability routing. The manuscript specifies the hierarchy but does not identify which routing policy was used for final inference; choose and document one before reproducing the evaluation.

## Tutorials

The notebooks use synthetic inputs and randomly initialized demonstration models. They illustrate interfaces only and do not reproduce paper results.

| Notebook | Contents |
| --- | --- |
| [01 — Feature extraction](tutorials/01_feature_extraction.ipynb) | Extract patch-level embeddings from example image patches. |
| [02 — MIL training](tutorials/02_mil_training.ipynb) | Train, save, reload, and apply MIL aggregator. |
| [03 — Hierarchical inference](tutorials/03_hierarchical_inference.ipynb) | Inspect the hierarchy and run the available routing implementations. |

## Citation

```bibtex
@article{liu2026focus,
  title={FOCUS: A Subspecialty Foundation Model for Intraoperative Central Nervous System Pathology},
  author={Liu, Xing and Guo, Yifan and Lv, Hongtai and Lou, Lei and Tan, Yuyi and others},
  journal={arXiv preprint arXiv:2610.1691},
  year={2026},
  url={https://arxiv.org/abs/2610.1691}
}
```

## Acknowledgements

We gratefully acknowledge the contributions of the following projects: [TRIDENT](https://github.com/mahmoodlab/TRIDENT), [DINOv2](https://github.com/facebookresearch/dinov2), and [H-Optimus-1](https://huggingface.co/bioptimus/H-optimus-1).
