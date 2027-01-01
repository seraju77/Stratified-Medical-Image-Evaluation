# Method

## Data and strata

| Dataset | Stratum | Training / validation / test |
|:--|:--|:--|
| HAM10000 | verification route (`dx_type`): biopsy 5,340, follow-up 3,704, consensus or confocal 971 | 7,037 / 985 / 1,993 images, split by lesion |
| Shenzhen + Montgomery | acquisition site: 662 and 138 images | five settings, see below |

The HAM10000 test set holds 1,075 biopsy, 739 follow-up and 179 other images. Biopsy is the only route that contains all seven classes, which is why it serves as the reference stratum.

Chest settings: a pooled random split (560/80/160), within-Shenzhen (462/67/133), within-Montgomery (96/14/28), Shenzhen → Montgomery (562/100/138) and Montgomery → Shenzhen (117/21/662). The size control trains Shenzhen → Montgomery on 40, 138 or 400 images, with three random subsets each.

## Protocol

**P1, optimism of the pooled score.** For a test set $`T`$, a reference stratum $`T_S`$ and a metric $`M`$,

```math
\Delta_M = M(T) - M(T_S).
```

Both scores are computed inside the same lesion-cluster resample. For the chest data the settings have different test sets, so the analogous difference is a descriptive contrast between evaluation settings, not the same estimand.

**P2, transport of an operating point.** The threshold $`\tau_A`$ is the $`\alpha`$-quantile of the negative scores on validation images $`V_A`$, either pooled or biopsy only. The transport gap is

```math
G_{A \to S} = \mathrm{Spec}_{T_S}(\tau_A) - \alpha.
```

With $`\nu_r`$ the share of stratum $`r`$ among all negatives, specificity decomposes as

```math
\mathrm{Spec}_T(\tau) - \mathrm{Spec}_0(\tau) = \sum_{r \neq 0} \nu_r \left[\mathrm{Spec}_r(\tau) - \mathrm{Spec}_0(\tau)\right],
```

so the pooled value exceeds the biopsy value by the share-weighted excess specificity of the other strata.

**P3, direction at matched source size.**

```math
D(n) = \mathrm{AUROC}_{S \to M}(n) - \mathrm{AUROC}_{M \to S}(n), \qquad n = 138.
```

The size dependence is summarised by $`\mathrm{AUROC}(n) = a + \beta \ln n`$. Matching the source size does not equalise the target sets or their prevalence.

**P4, recalibration budget.** In each of 200 draws, $`k`$ labelled target images ($`k/2`$ per class) are removed from the test set and used to fit Platt scaling, an intercept shift or a new threshold. With balanced accuracy $`B_0`$ before correction, $`B_k`$ after it and $`B^{\ast}`$ at the best threshold on all target labels,

```math
R(k) = \frac{B_k - B_0}{B^{\ast} - B_0}.
```

$`B^{\ast}`$ is an in-sample upper reference and could not be used in deployment. $`R(k)`$ becomes unstable when $`B^{\ast} - B_0`$ is small.

## VERA

**Route weights.** The target is a mixture of the observed distribution and the biopsy-confirmed one, which gives

```math
w(r) = \min\left\{5,\ \varepsilon + (1-\varepsilon)\,\frac{\mathbf{1}[r=0]}{\hat p(r=0)}\right\}.
```

With $`\hat p(r=0) = 0.535`$ and $`\varepsilon = 0.2`$, the weights are 1.69 for biopsy and 0.20 for the other routes. They have mean one, and the effective sample size is 0.64 of the training set.

**Class-conditional route adversary.** A two-layer network receives the features $`z`$ through a gradient-reversal layer and has one output row per class; the row of the true class predicts the route:

```math
\min_{\theta,\phi}\ \mathcal{L}_{\mathrm{cls}} - \lambda\,\mathcal{L}_{\mathrm{adv}}, \qquad \lambda(t) = 0.5\left[\frac{2}{1+e^{-10t}} - 1\right].
```

Conditioning on the class matters because the route predicts the label: the route alone separates malignant from benign test images with an AUROC of 0.78. Actinic keratosis, basal cell carcinoma and melanoma occur with a single route, so the adversary constrains the features of the other four classes only.

**Checkpoint selection.** The epoch with the best macro-F1 on biopsy-confirmed validation images is kept.

## Compared variants

| Key in code | Variant | What changes relative to ERM |
|:--|:--|:--|
| `erm` | ERM | reference: class-weighted cross-entropy |
| `cutmix` | CutMix | patch mixing with area-based labels |
| `clmix` | CLMix | CutMix with labels ordered by class severity and visible lesion evidence |
| `gdro` | Group DRO | worst-group objective over class × route |
| `dann` | DANN (route) | unconditional route adversary |
| `iw` | Route weights only | the weights of VERA alone |
| `vera` | VERA | weights + conditional adversary |
| `vera_uncond` | ablation | adversary not conditioned on the class |
| `vera_selall` | ablation | checkpoint selected on all validation images |
| `vera_eps_low`, `vera_eps_high` | ablation | $`\varepsilon = 0.05`$ and $`0.5`$ (one seed each) |

Every HAM10000 variant except `vera_selall` uses the biopsy-based checkpoint rule.

## Training settings

| Setting | HAM10000 | Chest radiographs |
|:--|:--|:--|
| Backbones (ImageNet weights, `timm`) | ConvNeXt-Tiny, DeiT-Small | ConvNeXt-Tiny, ResNet-50 |
| Input | 224 × 224 | 224 × 224, never mirrored |
| Batch size, epochs | 64, 15 | 24, 25 to 300 (about 1,000 steps or more) |
| Optimiser | AdamW, learning rate 1e-4 (adversary 1e-3), weight decay 0.05, one-cycle schedule | same, without adversary |
| Seeds | 0, 1, 2 | 0, 1, 2 |
| Calibration | one temperature per run, fitted on all validation images | same, on source-site images |

## Statistics

- **Seed variation** is the mean ± SD over three runs.
- **Test-sampling uncertainty** uses percentile bootstrap intervals: lesion clusters for HAM10000 and images for the chest data.
- **Comparisons with ERM** use 1,000 paired draws, with Holm correction within each backbone and metric.
- **Smallest detectable difference** is 2.8 bootstrap standard deviations (5% level, 80% power). For VERA against ERM in macro-F1 it is 0.035.
- P1 and the comparisons with ERM average the metric over seeds. P2, the AUROC values and P4 use seed-averaged probabilities, as does the matched-size interval in P3.
