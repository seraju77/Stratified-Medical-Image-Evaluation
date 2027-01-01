"""Redraw the result figures from the CSV files in results/tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "results/tables", ROOT / "results/figures"
BLUE, LIGHT, ORANGE, GREEN, GREY = "#1f5fa8", "#9fc0e4", "#d95f0e", "#2e9e6b", "#8a8a8a"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                     "legend.frameon": False, "legend.fontsize": 9.5, "savefig.dpi": 220, "figure.facecolor": "white"})
SHORT = {"Route weights only": "Weights", "DANN (route)": "DANN"}
MAIN = ["ERM", "CutMix", "CLMix", "Group DRO", "DANN (route)", "Route weights only", "VERA"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def ticks(ax):
    ax.set_xticks(range(len(MAIN)), [SHORT.get(m, m) for m in MAIN], rotation=35, ha="right")


def ham10000():
    p1 = pd.read_csv(TAB / "p1_ham10000_macro_f1.csv").query("backbone == 'ConvNeXt-Tiny'").set_index("variant").loc[MAIN]
    p2 = pd.read_csv(TAB / "p2_operating_point.csv").set_index("variant").loc[MAIN]
    mel = pd.read_csv(TAB / "melanoma_discrimination.csv").set_index("variant").loc[MAIN]
    x, err = np.arange(len(MAIN)), dict(ecolor="k", capsize=2, error_kw=dict(lw=0.8))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].bar(x - 0.2, p1.pooled, 0.4, yerr=p1.pooled_sd, color=LIGHT, label="all test images", **err)
    ax[0].bar(x + 0.2, p1.biopsy, 0.4, yerr=p1.biopsy_sd, color=BLUE, label="biopsy-confirmed", **err)
    ax[0].set(ylim=(0.6, 0.82), ylabel="macro-F1", title="P1  Pooled and biopsy-confirmed score")
    for i, (c, col, lab) in enumerate((("spec_all_pooled_thr", LIGHT, "pooled threshold, all images"),
                                       ("spec_biopsy_pooled_thr", ORANGE, "pooled threshold, biopsy"),
                                       ("spec_biopsy_biopsy_thr", BLUE, "biopsy threshold, biopsy"))):
        ax[1].bar(x + (i - 1) * 0.27, p2[c], 0.27, color=col, label=lab)
    ax[1].axhline(0.9, color="k", lw=0.9, ls="--")
    ax[1].set(ylim=(0.75, 1.0), ylabel="melanoma specificity", title="P2  Realised specificity (target 0.90)")
    ax[2].bar(x - 0.2, mel.auroc_all, 0.4, color=LIGHT, label="all test images")
    ax[2].bar(x + 0.2, mel.auroc_biopsy, 0.4, color=BLUE, label="biopsy-confirmed, 95% CI",
              yerr=[mel.auroc_biopsy - mel.auroc_biopsy_lo, mel.auroc_biopsy_hi - mel.auroc_biopsy], **err)
    ax[2].set(ylim=(0.8, 0.98), ylabel="melanoma AUROC", title="Melanoma discrimination")
    for a in ax:
        ticks(a)
        a.legend(loc="upper right")
    save(fig, "ham10000_results")


def chest():
    pr, sz = pd.read_csv(TAB / "chest_protocols.csv"), pd.read_csv(TAB / "p3_size_control.csv")
    rc = pd.read_csv(TAB / "p4_recalibration.csv").query("backbone == 'convnext_tiny'")
    t, x = pr[pr.backbone == "convnext_tiny"], np.arange(5)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    kw = dict(ecolor="k", capsize=2, error_kw=dict(lw=0.8))
    ax[0].bar(x - 0.27, t.auroc, 0.27, color=BLUE, label="AUROC", yerr=[t.auroc - t.auroc_lo, t.auroc_hi - t.auroc], **kw)
    ax[0].bar(x, t.bacc_best_threshold, 0.27, color=LIGHT, label="BAcc, best threshold")
    ax[0].bar(x + 0.27, t.bacc, 0.27, color=ORANGE, label="BAcc, source threshold",
              yerr=[t.bacc - t.bacc_lo, t.bacc_hi - t.bacc], **kw)
    ax[0].set_xticks(x, ["pooled\nsplit", "within\nShenzhen", "within\nMontg.", "Shenz. →\nMontg.",
                         "Montg. →\nShenz."], fontsize=9)
    ax[0].set(ylim=(0.6, 1.14), ylabel="score (95% CI)", title="Five evaluation settings")
    ax[0].set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax[0].legend(loc="upper center", ncol=3, fontsize=8.5, columnspacing=0.9, handlelength=1.2)
    for b, col, lab in (("convnext_tiny", BLUE, "ConvNeXt-Tiny"), ("resnet50", GREY, "ResNet-50")):
        s = sz[sz.backbone == b]
        f, m = s[s.direction.str.startswith("Shen")], s[s.direction.str.startswith("Mont")]
        ax[1].errorbar(f.n_source, f.auroc, yerr=f.auroc_sd, color=col, marker="o", capsize=2, label=f"{lab}, Shenzhen→Montgomery")
        ax[1].errorbar(m.n_source, m.auroc, yerr=m.auroc_sd, color=col, marker="*", ms=14, mfc="white", ls="none", capsize=2,
                       label=f"{lab}, Montgomery→Shenzhen")
    ax[1].set_xscale("log")
    ax[1].set_xticks([40, 138, 400, 662], ["40", "138", "400", "662"])
    ax[1].minorticks_off()
    ax[1].set(ylim=(0.45, 1.0), xlabel="labelled source images", ylabel="AUROC (mean ± SD, 3 runs)",
              title="P3  Direction at matched source size")
    ax[1].legend(loc="lower right", fontsize=8.5)
    ks = [0, 2, 4, 10, 20, 50, 100]
    for rule, col in (("platt", ORANGE), ("intercept", GREEN), ("threshold", BLUE)):
        for d, ls in (("Montgomery to Shenzhen", "-"), ("Shenzhen to Montgomery", "--")):
            u = rc[(rc.rule == rule) & (rc.direction == d)].sort_values("k")
            ax[2].plot(range(7), u.recovery, color=col, ls=ls, marker="o", ms=4,
                       label={"platt": "Platt scaling", "intercept": "intercept shift", "threshold": "new threshold"}[rule]
                       if ls == "-" else None)
    ax[2].plot([], [], color="k", ls="-", label="Montgomery→Shenzhen")
    ax[2].plot([], [], color="k", ls="--", label="Shenzhen→Montgomery")
    ax[2].axhline(0.8, color="k", lw=0.8, ls=":")
    ax[2].axhline(0, color="#bbbbbb", lw=0.8)
    ax[2].set_xticks(range(7), ks)
    ax[2].set(xlabel="labelled target images, k", ylabel="recovered share R(k)", title="P4  Recalibration budget (ConvNeXt-Tiny)")
    ax[2].legend(loc="lower right", fontsize=8.5)
    save(fig, "chest_results")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    ham10000()
    chest()
