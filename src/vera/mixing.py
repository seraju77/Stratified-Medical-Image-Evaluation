"""CutMix and CLMix (class-ordered CutMix), both applied with probability 0.5 per batch."""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

from .augment import IMG

PROB, BETA, TAU, TEMP = 0.5, 1.0, 0.30, 0.10


def _box(lam, device):
    side = max(8, int(IMG * math.sqrt(1 - lam)))
    cx, cy = random.randrange(IMG), random.randrange(IMG)
    x1, y1 = max(cx - side // 2, 0), max(cy - side // 2, 0)
    m = torch.zeros(1, 1, IMG, IMG, device=device)
    m[..., y1:min(y1 + side, IMG), x1:min(x1 + side, IMG)] = 1
    return m


def _visible(ea, eb, box):
    """Share of each image's evidence that is still visible after pasting."""
    a = (ea * (1 - box)).sum((1, 2, 3)) / (ea.sum((1, 2, 3)) + 1e-6)
    b = (eb * box).sum((1, 2, 3)) / (eb.sum((1, 2, 3)) + 1e-6)
    return a, b


def clmix_target(ya, yb, ra, rb, lam_area, severity, n_classes):
    """The more severe class is weighted by its visible evidence; ties share the label by visible evidence."""
    Ya, Yb = F.one_hot(ya, n_classes).float(), F.one_hot(yb, n_classes).float()
    area = lam_area[:, None] * Ya + (1 - lam_area[:, None]) * Yb
    pa, pb = torch.sigmoid((ra - TAU) / TEMP), torch.sigmoid((rb - TAU) / TEMP)
    ka, kb = severity[ya], severity[yb]
    a_hi = (ka > kb)[:, None]
    p_hi, p_lo = torch.where(a_hi[:, 0], pa, pb)[:, None], torch.where(a_hi[:, 0], pb, pa)[:, None]
    Y_hi, Y_lo = torch.where(a_hi, Ya, Yb), torch.where(a_hi, Yb, Ya)
    ordered = p_hi * Y_hi + (1 - p_hi) * (p_lo * Y_lo + (1 - p_lo) * area)
    s = ra + rb
    lv = torch.where(s > 1e-6, ra / (s + 1e-6), lam_area)[:, None]
    return torch.where((ka == kb)[:, None], lv * Ya + (1 - lv) * Yb, ordered)


def mix(name, x, evidence, y, n_classes, severity, prob=PROB):
    """Returns the (possibly) mixed batch and its soft targets. ``evidence`` may be a tensor or a function."""
    Y = F.one_hot(y, n_classes).float()
    if name is None or random.random() > prob:
        return x, Y
    perm = torch.randperm(len(y), device=x.device)
    yb, lam = y[perm], float(np.random.beta(BETA, BETA))
    if name == "cutmix":
        m = _box(lam, x.device)
        area = 1 - float(m.mean())
        return x * (1 - m) + x[perm] * m, area * Y + (1 - area) * Y[perm]
    if name != "clmix":
        raise ValueError(f"unknown mixing method {name!r}")
    ea = evidence() if callable(evidence) else evidence
    eb = ea[perm]
    boxes, a_hi, score = [_box(lam, x.device) for _ in range(8)], severity[y] >= severity[yb], []
    for m in boxes:  # keep the box that best preserves the more severe evidence
        ra, rb = _visible(ea, eb, m)
        pa, pb = torch.sigmoid((ra - TAU) / TEMP), torch.sigmoid((rb - TAU) / TEMP)
        score.append(torch.where(a_hi, pa + 0.5 * pb, pb + 0.5 * pa))
    m = torch.cat(boxes)[torch.stack(score).argmax(0)]
    ra, rb = _visible(ea, eb, m)
    target = clmix_target(y, yb, ra, rb, 1 - m.mean((1, 2, 3)), severity, n_classes)
    return x * (1 - m) + x[perm] * m, target
