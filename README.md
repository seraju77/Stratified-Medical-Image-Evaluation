<h1 align="center">Stratified Medical Image Evaluation</h1>

<p align="center">
  <b>What does a pooled test score hide?</b><br>
  A four-part evaluation protocol for medical image classifiers whose test images differ in<br>
  <i>how the diagnosis was verified</i> and <i>where the image was acquired</i>.
</p>

<p align="center">
  <a href="https://github.com/seraju77/Stratified-Medical-Image-Evaluation/actions/workflows/tests.yml"><img src="https://github.com/seraju77/Stratified-Medical-Image-Evaluation/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-1f5fa8" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-timm-d95f0e" alt="PyTorch">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2e9e6b" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#key-findings">Key findings</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproducing-the-study">Reproduce</a> ·
  <a href="#citation">Citation</a>
</p>

![Overview](assets/overview.png)

## Why stratify?

In HAM10000, the way a diagnosis was verified is closely linked to the diagnosis itself. Every follow-up image is a nevus, and every melanoma, basal cell carcinoma and actinic keratosis was confirmed by biopsy. A single pooled score therefore averages over easy and difficult subsets. A similar question arises for chest radiographs collected at different hospitals.

<p align="center"><img src="assets/route_by_class.png" width="560" alt="Verification route by diagnosis in HAM10000"></p>

## Key findings

ConvNeXt-Tiny trained with empirical risk minimisation (ERM), 95% bootstrap intervals in brackets.

| | Question | Result |
|:--|:--|:--|
| **P1** | How far does the pooled score exceed the score on biopsy-confirmed images? | Macro-F1 **0.748** pooled, **0.700** on biopsy; difference **0.048** [0.029, 0.079] |
| **P2** | Does a threshold keep its specificity on the stratum of use? | Set for 0.90 on pooled validation data, it gives **0.806** on biopsy images |
| **P3** | Is one transfer direction harder, or is its source set smaller? | At 138 source images the AUROC difference is **−0.008** [−0.080, 0.056]; equivalence is not established |
| **P4** | How many target labels repair the operating point? | **20** labels recover **84%** of the gap from Montgomery to Shenzhen, and 43% in the other direction |

## Method

### The protocol

| Estimand | Definition | Function |
|:--|:--|:--|
| **P1** Pooled-score optimism | $`\Delta_M = M(T) - M(T_S)`$ | `pooled_optimism` |
| **P2** Operating-point transport | $`G = \mathrm{Spec}_{T_S}(\tau_A) - \alpha`$ | `operating_point_transport` |
| **P3** Size-matched direction | $`D(n) = \mathrm{AUROC}_{A \to B}(n) - \mathrm{AUROC}_{B \to A}(n)`$ | `size_matched_direction` |
| **P4** Recalibration budget | $`R(k) = (B_k - B_0)\,/\,(B^{\ast} - B_0)`$ | `recalibration_budget` |

Each estimand comes with an interval or a distribution over draws, except P2, which is reported as a point estimate. The functions need only saved labels and predictions, so they work with any training framework.

### VERA: verification-route-aware training

![Framework](assets/framework.png)

VERA is a training method explored alongside the protocol. It targets the biopsy-confirmed distribution through three components:

1. **Route weights** move the training loss towards biopsy-confirmed images, with $`w(r)=\min\{5,\ \varepsilon+(1-\varepsilon)\,\mathbf{1}[r=0]/\hat p(r=0)\}`$.
2. **A class-conditional route adversary**, placed behind a gradient-reversal layer, discourages route information within each class.
3. **Biopsy-based checkpoint selection** keeps the epoch with the best macro-F1 on biopsy-confirmed validation images.

<p align="center"><img src="assets/vera_block.png" width="780" alt="The VERA training block"></p>

The derivations, training settings and statistical procedures are in [docs/method.md](docs/method.md).

## Results

### Skin lesions, by verification route

![HAM10000 results](results/figures/ham10000_results.png)

Macro-F1 on HAM10000, mean ± SD over three seeds (ConvNeXt-Tiny). The last two columns compare each variant with ERM on biopsy-confirmed images, using a paired lesion-cluster bootstrap with Holm correction.

| Variant | Pooled | Biopsy | Optimism [95% CI] | Difference from ERM [95% CI] | Holm *p* |
|:--|:-:|:-:|:-:|:-:|:-:|
| ERM | 0.748 ± 0.004 | 0.700 ± 0.009 | 0.048 [0.029, 0.079] | – | – |
| CutMix | 0.752 ± 0.002 | 0.705 ± 0.003 | 0.046 [0.027, 0.078] | +0.005 [−0.021, 0.031] | 1.00 |
| CLMix | 0.755 ± 0.019 | 0.703 ± 0.025 | 0.052 [0.035, 0.082] | +0.003 [−0.025, 0.034] | 1.00 |
| Group DRO | 0.677 ± 0.013 | 0.651 ± 0.010 | 0.026 [0.003, 0.065] | −0.049 [−0.091, −0.013] | 0.16 |
| DANN (route) | 0.734 ± 0.016 | 0.683 ± 0.012 | 0.050 [0.033, 0.087] | −0.017 [−0.050, 0.016] | 1.00 |
| Route weights only | 0.735 ± 0.005 | 0.692 ± 0.008 | 0.043 [0.025, 0.075] | −0.009 [−0.038, 0.026] | 1.00 |
| **VERA** | 0.705 ± 0.017 | 0.669 ± 0.022 | 0.036 [0.018, 0.065] | −0.032 [−0.058, −0.008] | 0.040 |
| VERA, unconditional adversary | 0.691 ± 0.015 | 0.681 ± 0.021 | 0.010 [−0.009, 0.037] | −0.019 [−0.055, 0.016] | 1.00 |
| VERA, selection on all validation | 0.706 ± 0.015 | 0.678 ± 0.019 | 0.028 [0.012, 0.054] | −0.023 [−0.049, 0.004] | 0.67 |
| VERA, ε = 0.05 (1 seed) | 0.683 | 0.651 | 0.032 [0.012, 0.064] | −0.049 [−0.086, −0.011] | 0.16 |
| VERA, ε = 0.5 (1 seed) | 0.720 | 0.696 | 0.024 [0.004, 0.054] | −0.005 [−0.050, 0.042] | 1.00 |

- The pooled score was higher than the biopsy score for all eleven variants, and the interval excluded zero for ten of them.
- **No variant, VERA included, showed a statistically supported gain over ERM on biopsy-confirmed images.** VERA was 0.032 lower on ConvNeXt-Tiny and comparable on DeiT-Small (+0.005 [−0.031, 0.033]).
- VERA had a smaller pooled-to-biopsy gap than ERM (0.036 against 0.048), and called fewer biopsy melanomas nevi (27% against 32%) while calling more nevi melanoma (11% against 6%).
- In total, 128 of 1,075 biopsy images, including 49 melanomas, were misclassified by every variant.

### Chest radiographs, by acquisition site

![Chest radiograph results](results/figures/chest_results.png)

| Setting (test images) | AUROC [95% CI] | Drop in AUROC from pooled | Drop in balanced accuracy from pooled |
|:--|:-:|:-:|:-:|
| Pooled random split (160) | 0.979 [0.951, 0.997] | – | – |
| Within Shenzhen (133) | 0.966 [0.934, 0.988] | 0.014 [−0.021, 0.049] | 0.039 [−0.020, 0.098] |
| Within Montgomery (28) | 0.922 [0.796, 0.995] | 0.058 [−0.021, 0.185] | 0.118 [−0.018, 0.290] |
| Shenzhen → Montgomery (138) | 0.957 [0.920, 0.984] | 0.023 [−0.018, 0.063] | **0.095** [0.027, 0.163] |
| Montgomery → Shenzhen (662) | 0.871 [0.844, 0.899] | **0.108** [0.073, 0.143] | **0.230** [0.180, 0.277] |

From Shenzhen to Montgomery, the ranking of images is largely preserved while balanced accuracy at the source threshold falls. This points to the operating point rather than to discrimination. With two labelled images, correction can lower performance, so very small budgets call for caution.

### Error and visual analysis

![Error analysis](results/figures/error_analysis.png)

*(a, b) Row-normalised confusion matrices on biopsy images. (c) How well the route of a nevus can be read from the model output and from its features. (d, e) t-SNE of nevus features, coloured by route.*

![Evidence maps](results/figures/evidence_maps.png)

*Class-evidence maps. (a) Biopsy-confirmed melanomas missed by ERM, with the ERM and VERA maps. (b) Confident errors on chest radiographs.*

The route stays readable from the features of every variant (linear-probe AUROC of at least 0.98 within nevi), which suggests that the adversary did not remove it. All tables are discussed in [docs/results.md](docs/results.md).

## Quick start

```bash
git clone https://github.com/seraju77/Stratified-Medical-Image-Evaluation.git
cd Stratified-Medical-Image-Evaluation
pip install -e .
python examples/quickstart.py      # synthetic data, no GPU needed
```

Applying the protocol to your own predictions:

```python
from strateval import pooled_optimism, operating_point_transport, recalibration_budget

# P1: preds may be one array of predicted labels or a list with one array per seed
pooled_optimism(y, preds, reference=is_biopsy, groups=lesion_id, n_classes=7)

# P2: choose the threshold on validation data, read it on each test stratum
operating_point_transport(val_score, val_is_melanoma, val_is_biopsy,
                          test_score, test_is_melanoma, test_is_biopsy, specificity=0.90)

# P4: balanced accuracy after correction with k labelled target images
recalibration_budget(y_target, logit_target, budgets=(0, 4, 10, 20, 50))
```

## Reproducing the study

```bash
pip install -e ".[train,dev]"
python scripts/train_ham10000.py --data data/ham10000 --variants erm vera
python scripts/train_chest.py    --data data/chest
python scripts/evaluate.py       --ham runs/ham10000 --chest runs/chest --out results/new_run
python scripts/make_figures.py   # redraws the result figures from results/tables
```

The reported numbers come from the three notebooks in [`notebooks/`](notebooks), which were run on Kaggle. The package in `src/` is a cleaner version of the same code. It is covered by unit tests and short CPU runs, but the full experiments have not been repeated with it, so small numerical differences are possible. Data preparation and run times are described in [docs/reproduce.md](docs/reproduce.md).

```text
├── src/strateval/     protocol P1–P4, metrics, bootstrap and Holm correction
├── src/vera/          VERA and the compared variants: data, augmentation, mixing, training
├── scripts/           training, evaluation and figure scripts
├── notebooks/         the Kaggle notebooks behind the reported numbers
├── results/           result tables (CSV) and figures
├── docs/              method, results and reproduction notes
├── examples/          quick start on synthetic data
└── tests/             unit tests and CPU checks of every variant
```

## Data

The images are not redistributed here. Please obtain them from the original sources and follow their terms.

| Dataset | Images | Source |
|:--|:--|:--|
| HAM10000 | 10,015 dermatoscopic images, 7 classes | [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) |
| Shenzhen and Montgomery | 662 + 138 chest radiographs | [Jaeger et al., 2014](https://doi.org/10.3978/j.issn.2223-4292.2014.11.20) |

## Scope

This is research code and is not intended for clinical use. The HAM10000 route describes how this benchmark was assembled, not clinical practice in general. The chest experiments cover two collections, and the within-Montgomery test set has only 28 images.

## Citation

If this repository is useful in your work, please cite it with the metadata in [`CITATION.cff`](CITATION.cff) (GitHub's **Cite this repository** button).

## License and contact

The code is released under the [MIT License](LICENSE). Sample images in the figures belong to the datasets above and remain under their original terms.

**Md Serajun Nabi**, Multimedia University, Malaysia · [GitHub](https://github.com/seraju77) · [ORCID](https://orcid.org/0009-0000-5729-7640) · [Google Scholar](https://scholar.google.com/citations?user=a7WHcpsAAAAJ)
