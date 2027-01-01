# Results

Every table is available as CSV in [`results/tables`](../results/tables). Values are rounded to three decimals, as printed by the analysis notebook.

| File | Content |
|:--|:--|
| `route_by_class.csv` | images per verification route and class |
| `p1_ham10000_macro_f1.csv` | pooled and biopsy macro-F1, optimism, difference from ERM |
| `p2_operating_point.csv` | specificity and sensitivity of pooled and biopsy thresholds |
| `melanoma_discrimination.csv` | melanoma AUROC and sensitivity at 90% specificity |
| `calibration_ece.csv` | expected calibration error by route |
| `recall_by_class_biopsy.csv` | recall of each class on biopsy images |
| `chest_protocols.csv`, `chest_drop_from_pooled.csv` | five chest settings and their contrast with the pooled split |
| `p3_size_control.csv`, `p3_matched_direction.csv` | source-size control and matched direction |
| `p4_recalibration.csv` | balanced accuracy and recovered share for each label budget |
| `chest_mixing_vs_erm.csv` | CutMix and CLMix against ERM |

## Skin lesions

**P1.** For ERM, macro-F1 was 0.748 on all test images and 0.700 on biopsy-confirmed images. Nevi explain much of the difference: recall was 0.999 for follow-up nevi and 0.879 for biopsy-confirmed nevi. The ranking of variants was similar under both scores (Spearman 0.94).

**P2.** A melanoma threshold set for 0.90 specificity on pooled validation images gave 0.899 on all test images and 0.806 on biopsy images. Setting it on biopsy validation images raised the biopsy specificity to 0.877, and sensitivity changed from 0.767 to 0.670.

**Variants.** No variant showed a supported improvement over ERM on biopsy images. On ConvNeXt-Tiny, VERA was 0.032 lower in macro-F1 [0.008, 0.058 lower] with a Holm-adjusted *p* of 0.040. On DeiT-Small the difference was +0.005 [−0.031, 0.033]. Melanoma AUROC on biopsy images was close for ERM (0.882) and VERA (0.878), with overlapping intervals.

**Route information.** A linear probe separated follow-up from biopsy nevi with an AUROC of 0.998 for ERM and 0.993 for VERA. The predicted nevus probability carried less route information under VERA (0.581 against 0.947). This suggests that VERA changed the output more than the representation.

**Calibration.** After temperature scaling, the calibration error of ERM was 0.025 on biopsy and 0.022 on follow-up images. For VERA it was 0.033 and 0.169, which is consistent with the lower weight given to follow-up images in training.

## Chest radiographs

**Settings.** AUROC was 0.979 on the pooled split, 0.957 from Shenzhen to Montgomery and 0.871 from Montgomery to Shenzhen (ConvNeXt-Tiny). Balanced accuracy at the source threshold was 0.943, 0.847 and 0.713.

**P3.** With 138 source images in both directions, the AUROC difference from seed-averaged predictions was −0.008 [−0.080, 0.056]. The single-run means were 0.825 ± 0.037 and 0.853 ± 0.020. The Shenzhen → Montgomery average combines models trained on different subsets and therefore sees more distinct images, so the small difference should be read with care. The interval lies within ±0.10 but not within ±0.05, so equivalence is not established.

**P4.** From Montgomery to Shenzhen, 20 labelled images raised balanced accuracy from 0.713 to 0.794 with Platt scaling, which is 84% of the distance to the best threshold (0.810). From Shenzhen to Montgomery the recovered share was 43% at 20 labels and 53% to 55% at 50 labels. With two labels, Platt scaling lowered balanced accuracy in both directions.

**Site information.** Simple intensity statistics identified the acquisition site almost perfectly (AUROC 1.00), while the site label alone predicted disease close to chance on the pooled test set (0.53).

## Limitations

- HAM10000 reflects one benchmark, and its route labels are not evidence of verification practice in clinics.
- There are three seeds per configuration, and one for the two $`\varepsilon`$ ablations.
- Bootstrap intervals describe test sampling on a fixed split, not variation between splits.
- The chest data come from two collections, and small test sets lead to wide intervals.
