"""Bootstrap resampling, percentile intervals and multiplicity correction."""
import numpy as np


def cluster_bootstrap(groups, n_boot=1000, seed=0):
    """Index arrays from resampling whole clusters (e.g. lesions) with replacement."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
            for _ in range(n_boot)]


def image_bootstrap(y, n_boot=1000, seed=0):
    """Image-level resamples of a binary problem; draws that contain a single class are skipped."""
    y, rng, out = np.asarray(y), np.random.default_rng(seed), []
    for _ in range(n_boot):
        ix = rng.integers(len(y), size=len(y))
        if y[ix].min() != y[ix].max():
            out.append(ix)
    return out


def percentile_interval(draws, level=0.95):
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    a = 100 * (1 - level) / 2
    return float(np.percentile(d, a)), float(np.percentile(d, 100 - a))


def holm(p_values):
    """Holm step-down adjusted p-values, returned in the input order."""
    p = np.asarray(p_values, float)
    order, m = np.argsort(p), len(p)
    adjusted = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1)
    out = np.empty(m)
    out[order] = adjusted
    return out
