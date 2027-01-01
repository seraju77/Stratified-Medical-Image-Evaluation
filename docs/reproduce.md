# Reproducing the study

## Data

Place the images in any layout; the loaders search the folder recursively.

```text
data/ham10000/   HAM10000_metadata.csv and the ISIC_*.jpg files
data/chest/      the Shenzhen and Montgomery CXR_png folders (CHNCXR_*.png, MCUCXR_*.png)
```

On Kaggle, the notebooks use `kmader/skin-cancer-mnist-ham10000` and `kmader/pulmonary-chest-xray-abnormalities`. The chest dataset has to include both collections.

## Notebooks

| Order | Notebook | Runs | Hardware and time |
|:-:|:--|:--|:--|
| 1 | `01_ham10000_training.ipynb` | 38 | GPU, more than one session (5.5 h budget each) |
| 2 | `02_chest_training.ipynb` | 108 | GPU, about 4.5 h |
| 3 | `03_stratified_analysis.ipynb` | – | CPU, about 5 min |

Attach the outputs of notebooks 1 and 2 to notebook 3. It rebuilds the splits and stops if they differ from the training splits. Splits depend on the scikit-learn version, so use one version throughout.

## Scripts

`scripts/train_ham10000.py` and `scripts/train_chest.py` skip finished runs and can be resumed. Each run is stored as one `.npz` file with validation and test logits, labels, strata and groups, and `scripts/evaluate.py` needs only these files.

```bash
python scripts/train_ham10000.py --data data/ham10000 --backbones convnext_tiny deit_small_patch16_224 \
    --variants erm cutmix clmix gdro dann iw vera vera_uncond vera_selall
python scripts/train_ham10000.py --data data/ham10000 --variants vera_eps_low vera_eps_high --seeds 0
```

The study trained DeiT-Small with `erm`, `gdro` and `vera` only.

## Tests

```bash
pip install -e ".[train,dev]"
pytest
```

The tests compare the metrics with scikit-learn, check the specificity decomposition and the recalibration rules, and run every training variant for a few steps on random images on the CPU.
