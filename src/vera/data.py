"""Datasets, splits and lesion masks. Routes: 0 biopsy, 1 follow-up, 2 consensus or confocal."""
import glob
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

CACHE = 256
HAM_CLASSES = ["nv", "bkl", "df", "vasc", "akiec", "bcc", "mel"]
HAM_SEVERITY = [0, 0, 0, 0, 1, 2, 3]
ROUTES = {"histo": 0, "follow_up": 1, "consensus": 2, "confocal": 2}


def read_rgb(path):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(cv2.resize(im, (CACHE, CACHE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def _load(paths):
    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(read_rgb, paths)))


def lesion_mask(im):
    """Otsu lesion mask on the L channel (used only by CLMix), with a central disc as fallback."""
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0], (7, 7), 0)
    yy, xx = np.mgrid[:CACHE, :CACHE]
    d = np.sqrt((yy - CACHE / 2) ** 2 + (xx - CACHE / 2) ** 2) / CACHE
    inside = d < 0.52
    th, _ = cv2.threshold(g[inside].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ((g < th) & inside).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n > 1:
        score = [st[i, cv2.CC_STAT_AREA] * np.exp(-4 * np.linalg.norm(cen[i] - CACHE / 2) / CACHE) for i in range(1, n)]
        m = (lab == 1 + int(np.argmax(score))).astype(np.uint8)
    return (d < 0.25).astype(np.uint8) if not 0.01 <= m.mean() <= 0.85 else m


def _subset(idx, **arrays):
    return {k: v[idx] for k, v in arrays.items()}


def _group_split(y, groups, frac, seed=0):
    n = max(2, int(round(1 / frac)))
    return next(StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(y, y, groups))


def load_ham10000(root):
    """Lesion-grouped 70/10/20 split of HAM10000 with the verification route of every image."""
    root = Path(root)
    meta_file = next(iter(root.rglob("HAM10000_metadata*")), None)
    if meta_file is None:
        raise FileNotFoundError(f"HAM10000_metadata.csv not found below {root}")
    meta = pd.read_csv(meta_file)
    files = {Path(p).stem: p for p in glob.glob(f"{root}/**/ISIC_*.jpg", recursive=True)}
    meta = meta[meta.image_id.isin(files)].reset_index(drop=True)
    y = meta.dx.map({c: i for i, c in enumerate(HAM_CLASSES)}).values
    g, r = meta.lesion_id.values.astype(str), meta.dx_type.map(ROUTES).values.astype(int)
    X = _load([files[i] for i in meta.image_id])
    with ThreadPoolExecutor(8) as ex:
        E = np.stack(list(ex.map(lesion_mask, X)))
    tv, te = _group_split(y, g, 0.2)
    a, b = _group_split(y[tv], g[tv], 0.125)
    full = dict(X=X, E=E, y=y, g=g, r=r)
    return dict(n_classes=7, severity=HAM_SEVERITY, chest=False, evidence="mask",
                train=_subset(tv[a], **full), val=_subset(tv[b], **full), test=_subset(te, **full))


def chest_settings(y, site):
    """The five protocols and the nine size-control subsets as {name: (train, val, test) indices}."""
    sh, mc, every = np.where(site == 0)[0], np.where(site == 1)[0], np.arange(len(y))

    def three(idx):
        a, te = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=0).split(idx, y[idx]))
        b, va = next(StratifiedShuffleSplit(1, test_size=0.125, random_state=0).split(idx[a], y[idx[a]]))
        return idx[a][b], idx[a][va], idx[te]

    def two(src, tgt):
        a, b = next(StratifiedShuffleSplit(1, test_size=0.15, random_state=0).split(src, y[src]))
        return src[a], src[b], tgt

    plan = {"pooled": three(every), "within_shenzhen": three(sh), "within_montgomery": three(mc),
            "s2m": two(sh, mc), "m2s": two(mc, sh)}
    for n in (40, 138, 400):
        for rep in range(3):
            a, _ = next(StratifiedShuffleSplit(1, train_size=n, random_state=100 + rep).split(sh, y[sh]))
            plan[f"s2m_n{n}_r{rep}"] = two(sh[a], mc)
    return plan


def load_chest(root):
    """Shenzhen (site 0) and Montgomery (site 1); the label is the last digit of the file name."""
    pat = re.compile(r"(CHNCXR|MCUCXR)_\d+_[01]\.png$")
    files = {Path(p).name: p for p in glob.glob(f"{root}/**/*.png", recursive=True)
             if Path(p).parent.name == "CXR_png" and pat.match(Path(p).name)}
    names = sorted(files)
    if not names:
        raise FileNotFoundError(f"no Shenzhen or Montgomery images in a CXR_png folder below {root}")
    y = np.array([int(n[:-4].split("_")[-1]) for n in names])
    site = np.array([0 if n.startswith("CHN") else 1 for n in names])
    X = _load([files[n] for n in names])
    full = dict(X=X, E=np.ones(X.shape[:3], np.uint8), y=y, g=np.array(names), r=site)
    return {name: dict(n_classes=2, severity=[0, 1], chest=True, evidence="cam",
                       **{s: _subset(ix, **full) for s, ix in zip(("train", "val", "test"), idx)})
            for name, idx in chest_settings(y, site).items()}
