"""Apply the protocol to saved runs: P1 and P2 for HAM10000, P3 and P4 for the chest radiographs."""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from strateval import (auroc, fit_temperature, holm, loglinear_size_fit, operating_point_transport, paired_difference,
                       pooled_optimism, recalibration_budget, size_matched_direction, softmax)

MELANOMA = 6


def load_runs(folder):
    """{run name without the seed: [runs ordered by seed]}, each with one temperature fitted on its validation set."""
    runs = defaultdict(list)
    for f in sorted(Path(folder).glob("*.npz")):
        a = dict(np.load(f))
        t = fit_temperature(a["val_logits"], a["val_y"])
        a["val_prob"], a["test_prob"] = softmax(a["val_logits"] / t), softmax(a["test_logits"] / t)
        runs[f.stem.rsplit("__s", 1)[0]].append(a)
    return runs


def mean_prob(runs, key="test_prob"):
    return np.mean([r[key] for r in runs], 0)


def ham10000(folder, out):
    runs = load_runs(folder)
    p1, p2, diff = [], [], []
    for name, rs in runs.items():
        variant, backbone = name.split("__")
        y, g, biopsy = rs[0]["test_y"], rs[0]["test_group"], rs[0]["test_stratum"] == 0
        pred = [r["test_prob"].argmax(1) for r in rs]
        p1.append(dict(variant=variant, backbone=backbone, seeds=len(rs), **pooled_optimism(y, pred, biopsy, g, 7)))
        vy, vb = rs[0]["val_y"], rs[0]["val_stratum"] == 0
        for row in operating_point_transport(mean_prob(rs, "val_prob")[:, MELANOMA], vy == MELANOMA, vb,
                                             mean_prob(rs)[:, MELANOMA], y == MELANOMA, biopsy):
            p2.append(dict(variant=variant, backbone=backbone, **row))
        ref = runs.get(f"erm__{backbone}")
        if variant != "erm" and ref:
            d = paired_difference(y[biopsy], [p[biopsy] for p in pred],
                                  [r["test_prob"].argmax(1)[biopsy] for r in ref], g[biopsy], 7)
            diff.append(dict(variant=variant, backbone=backbone, **d))
    pd.DataFrame(p1).to_csv(out / "p1_pooled_optimism.csv", index=False)
    pd.DataFrame(p2).to_csv(out / "p2_operating_point.csv", index=False)
    if diff:
        diff = pd.DataFrame(diff)
        diff["p_holm"] = diff.groupby("backbone").p_value.transform(lambda s: holm(s.values))
        diff.to_csv(out / "variants_vs_erm.csv", index=False)


def chest(folder, out):
    runs = load_runs(folder)
    logit = lambda p: np.log(np.clip(p[:, 1], 1e-6, 1)) - np.log(np.clip(p[:, 0], 1e-6, 1))  # noqa: E731
    p3, fits, p4 = [], [], []
    for b in sorted({k.split("__")[2] for k in runs}):
        size, n138 = [], []
        for name, rs in runs.items():
            setting, variant, backbone = name.split("__")
            m = re.fullmatch(r"s2m(?:_n(\d+)_r\d)?", setting)
            if backbone != b or variant != "erm" or not m:
                continue
            size += [(int(m.group(1) or 662), auroc(r["test_y"] == 1, r["test_prob"][:, 1])) for r in rs]
            n138 += rs if m.group(1) == "138" else []
        if len({n for n, _ in size}) > 1:
            fits.append(dict(backbone=b, **loglinear_size_fit(*zip(*size))))
        back = runs.get(f"m2s__erm__{b}")
        if n138 and back:
            p3.append(dict(backbone=b, **size_matched_direction(n138[0]["test_y"], mean_prob(n138)[:, 1],
                                                                back[0]["test_y"], mean_prob(back)[:, 1])))
        for setting in ("s2m", "m2s"):
            rs = runs.get(f"{setting}__erm__{b}")
            if rs:
                res = recalibration_budget(rs[0]["test_y"], logit(mean_prob(rs)))
                p4 += [dict(backbone=b, direction=setting, b0=res["b0"], best=res["best"], **r) for r in res["rows"]]
    for name, rows in (("p3_size_matched_direction", p3), ("p3_size_fit", fits), ("p4_recalibration_budget", p4)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ham", help="folder with the HAM10000 runs")
    p.add_argument("--chest", help="folder with the chest runs")
    p.add_argument("--out", default="results/new_run")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.ham:
        ham10000(a.ham, out)
    if a.chest:
        chest(a.chest, out)
    print("tables written to", out)
