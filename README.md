# Deep Learning Models Integrating Attention Mechanisms for Military Camouflaged Object Detection

Official companion repository for experiments on **camouflaged military object detection and segmentation** using **attention-enhanced deep convolutional networks** on the **ACD1K** dataset.

## Article information

| Field | Detail |
|--------|--------|
| **Title** | Deep Learning Models Integrating Attention Mechanisms For Military Camouflaged Object Detection |
| **Journal** | El-Cezeri Journal of Science and Engineering |
| **Year / Volume / Issue** | 2026, Volume 13, Issue 2 |
| **Pages** | 146–160 |
| **DOI** | [10.31202/ecjse.1747013](https://doi.org/10.31202/ecjse.1747013) |
| **Publisher page** | [DergiPark article 1747013](https://dergipark.org.tr/en/pub/ecjse/article/1747013) |

## Overview

This work addresses **detection and pixel-wise segmentation** of **military camouflaged objects** in visually complex scenes where objects **blend into the background**. Classical image processing is often insufficient because **texture and color statistics** of foreground and background are highly similar. We therefore employ **CNN-based segmentation** strengthened by **attention mechanisms** to emphasize informative spatial locations and suppress clutter.

**Repository role:** the study was originally implemented as **TensorFlow / Keras Jupyter notebooks** (with ResNet-50 backbones, optional CLAHE, Albumentations augmentation, and K-fold training). A **modular script-based pipeline** under `src/` now complements the notebooks (notebooks are unchanged and remain the archival record). This README and the `docs/` directory explain the **experiment flow**, **model ideas**, and **how to run** both workflows.

## Problem definition

Camouflaged military objects are designed to **minimize visual saliency**. Segmentation is challenging because:

- boundaries are low-contrast,
- global appearance mimics natural surroundings,
- small annotation errors or class imbalance can distort naive accuracy.

We frame the task as **binary semantic segmentation**: predict a mask indicating the camouflaged object at each pixel.

## Dataset

We use the **ACD1K Adaptive Camouflage Dataset**. The dataset is **not redistributed** here. See [`docs/DATASET.md`](docs/DATASET.md) for acquisition notes, recommended folder layout, and how notebook paths map to your disk.

## Methodology

1. Load paired RGB images and segmentation masks.
2. Preprocess (resize, optional **CLAHE**, normalize, binarize masks).
3. Train **Attention U-Net** or **Attention U-Net++** with a **ResNet-50** encoder.
4. Optimize with **Adamax** or **Adam** (and other ablations in notebook filenames).
5. Evaluate with **accuracy, precision, recall, F1, and IoU** (plus auxiliary metrics in code—see [`docs/EVALUATION_METRICS.md`](docs/EVALUATION_METRICS.md)).

## Model architectures

- **Attention U-Net + ResNet-50:** deep encoder features with **U-shaped** decoding; **attention gates** on skip connections help **suppress irrelevant background** activations.
- **Attention U-Net++ + ResNet-50:** **nested / dense skip** pathways enrich multi-scale fusion; combined with attention for **selective feature integration**.

Details and file mapping: [`docs/MODEL_ARCHITECTURE.md`](docs/MODEL_ARCHITECTURE.md).

## Preprocessing

- **CLAHE** in LAB space improves **local contrast**, which can make **weak boundaries** slightly more separable before CNN analysis.
- Resizing, intensity scaling, mask thresholding, and optional **Albumentations** geometric augmentation are documented in [`docs/PREPROCESSING.md`](docs/PREPROCESSING.md).

## Training configuration

Hyperparameters (including **Adamax**, **Adam**, **learning rate 1e-5**, **dropout 0.2**) are documented with a **paper vs notebook** split in [`docs/TRAINING.md`](docs/TRAINING.md).

## Evaluation metrics

Segmentation performance is reported using **accuracy, precision, recall, F1-score, and IoU**. IoU is particularly important because it reflects **spatial overlap** quality, not only dominant-class pixel correctness. See [`docs/EVALUATION_METRICS.md`](docs/EVALUATION_METRICS.md).

## Experimental results (paper)

Summary table and interpretation: [`docs/RESULTS.md`](docs/RESULTS.md).

- **Attention U-Net + CLAHE + Adamax + lr 1e-5 + dropout 0.2:** Accuracy **96.88%**, IoU **92.01%**.
- **Attention U-Net++ + Adam:** Accuracy **98.32%**, IoU **82.09%**.

## How to run

### Notebooks (archival / original experiments)

1. Install Python 3.10+ and create a virtual environment.
2. `pip install -r requirements.txt`
3. Download **ACD1K** and set notebook `PATH` variables to your local split.
4. Launch Jupyter and run the appropriate notebook (see **Repository structure** below).

### Scripts (modular pipeline)

See **Script-based Usage** below for `train` / `evaluate` / `predict` commands.

Full checklist: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Script-based Usage

Run commands from the **repository root** (the directory that contains the `src` folder).

### Install

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

### Train

```bash
python -m src.training.train --config config/paper_attention_unet_clahe_adamax.yaml
```

### Evaluate

```bash
python -m src.evaluation.evaluate --config config/paper_attention_unet_clahe_adamax.yaml --checkpoint checkpoints/attention_unet_paper.keras --split test
```

### Predict

```bash
python -m src.evaluation.predict --config config/paper_attention_unet_clahe_adamax.yaml --checkpoint checkpoints/attention_unet_paper.keras --input path/to/images/ --output outputs/predictions
```

Paper-oriented configs also include [`config/paper_attention_unetpp_adam.yaml`](config/paper_attention_unetpp_adam.yaml). See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for **notebook vs script** differences and migration notes.

## Repository structure

```text
.
├── README.md                 # This file
├── CITATION.cff              # Machine-readable citation metadata
├── requirements.txt        # Python dependencies for notebooks
├── config/
│   ├── example_config.yaml
│   ├── paper_attention_unet_clahe_adamax.yaml
│   └── paper_attention_unetpp_adam.yaml
├── docs/                     # Detailed documentation (English)
│   ├── DATASET.md
│   ├── MODEL_ARCHITECTURE.md
│   ├── PREPROCESSING.md
│   ├── TRAINING.md
│   ├── EVALUATION_METRICS.md
│   ├── RESULTS.md
│   └── REPRODUCIBILITY.md
├── src/
│   ├── data/                 # Dataset + preprocessing
│   ├── models/               # Attention U-Net / U-Net++ builders
│   ├── training/             # train.py, losses, metrics, callbacks
│   ├── evaluation/         # evaluate.py, predict.py, visualization
│   ├── utils/                # config, seed, paths
│   └── experiment_guide.py   # Notebook + script navigation (no TF imports)
├── mimariler/                # Architecture / flow diagrams (PNG)
├── checkpoints/              # Local weight saves (gitignored patterns)
├── outputs/                  # Local predictions / metrics / figures (gitignored patterns)
├── att unet *.ipynb          # Attention U-Net experiments (ResNet-50)
└── att-unet++*.ipynb         # Attention U-Net++ experiments (ResNet-50)
```

## Citation

If you use this code or these experiment details, please cite the article:

```bibtex
@article{Sengoz2026CamouflagedObjectDetection,
  title={Deep Learning Models Integrating Attention Mechanisms For Military Camouflaged Object Detection},
  author={Şengöz, Nilgün and Karaman, Gül and Çeliker, Mert Samet and Çan, Nazmi Yücel},
  journal={El-Cezeri Journal of Science and Engineering},
  volume={13},
  number={2},
  pages={146--160},
  year={2026},
  doi={10.31202/ecjse.1747013}
}
```

## Authors

- Nilgün Şengöz  
- Gül Karaman  
- Mert Samet Çeliker  
- Nazmi Yücel Çan  

(Affiliations as listed in the published article.)

## Acknowledgement

We would like to thank all contributors, supervisors, and colleagues who supported this research.

## License / usage note

- **Dataset:** ACD1K is subject to its **original license**; do not redistribute bundled data via this repository.
- **Weights:** pretrained or fine-tuned model files can be large; **do not commit** them to Git. Use `checkpoints/` locally (see `.gitignore`).
- **Code license:** unless a separate `LICENSE` file is added by the authors, all rights are reserved; contact the authors for terms of reuse beyond academic citation norms.

---

## Türkçe kısa özet

Bu depo, **kamufle askerî nesnelerin** görüntüde **tespit ve segmentasyonu** için **dikkat mekanizmalarıyla güçlendirilmiş derin öğrenme** modellerini (ResNet-50 tabanlı **Attention U-Net** ve **Attention U-Net++**) **ACD1K** veri seti üzerinde inceleyen çalışmanın **not defteri tabanlı** kodlarını ve **deney/dokümantasyon** kılavuzunu sunar. Ayrıntılı açıklamalar için yukarıdaki İngilizce bölümler ve `docs/` klasörüne bakınız.
