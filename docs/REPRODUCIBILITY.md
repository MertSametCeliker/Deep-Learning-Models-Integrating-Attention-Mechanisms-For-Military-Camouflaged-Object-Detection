# Reproducibility

## Environment

- **OS:** Windows, Linux, or macOS with a 64-bit Python environment.
- **Python:** 3.10 or 3.11 recommended (match your TensorFlow wheel availability).
- **GPU:** strongly recommended for training; CPU runs may be impractical at the default resolution and epoch count.

## Install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

## Dataset layout

Prepare **ACD1K** locally. See `docs/DATASET.md` for the recommended `dataset/train|val|test/{images,masks}` layout and for how notebook `PATH` variables map to your disk.

## Seeds

Notebooks set, for example:

- `SEED = 42`
- `tf.random.set_seed(SEED)`
- `np.random.seed(SEED)`

Re-run after fixing all random sources (Python `random`, NumPy, TF, data shuffling order) for bit-wise reproducibility—**full bitwise reproducibility across TF/GPU is not always guaranteed**.

## Training (Jupyter)

```bash
jupyter lab
```

Open the notebook that matches your experiment:

- **Attention U-Net:** `att unet *.ipynb`
- **Attention U-Net++:** `att-unet++*.ipynb`

Execute cells top to bottom. Update **`PATH`** and directory constants to your local dataset.

**TODO:** there is no `python train.py` entry point yet; training is **notebook-driven only**.

## Evaluation / testing

Evaluation occurs in the same notebooks after training (`model.evaluate`, fold summaries, CSV exports). Follow the sections labeled for testing or final evaluation in the notebook you used.

## Inference / prediction

Inference logic (if present) is embedded in visualization or evaluation cells near the end of each notebook. **There is no standalone `predict.py` in this repository.**

**TODO:** add a small CLI or script that loads `checkpoints/` and runs batch inference if you need repeatable deployment inference.

## Model weights placement

1. Create `checkpoints/` locally (tracked with `.gitkeep`; large files are gitignored).
2. When saving from notebooks, prefer pointing `ModelCheckpoint` to `checkpoints/` instead of committing `.h5` / `.keras` files to Git.
3. To resume training or evaluate, load weights from the same path you used when saving.

## Config reference

`config/example_config.yaml` lists hyperparameters and paths for future scripting; notebooks currently use in-notebook constants.

## Figures and exports

Recommended local output locations (ignored by git except `.gitkeep`):

- `outputs/figures/`
- `outputs/metrics/`
- `outputs/predictions/`

Legacy notebooks may still write to `Project_Outputs/`; that path is gitignored.
