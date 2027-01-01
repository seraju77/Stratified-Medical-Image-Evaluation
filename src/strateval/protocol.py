"""The four estimands of the stratified evaluation protocol.

P1  pooled_optimism              pooled score minus the score on the reference stratum
P2  operating_point_transport    does a threshold keep its specificity on the stratum of use?
P3  size_matched_direction       cross-site direction effect at equal source size
P4  recalibration_budget         how many target labels repair the operating point?

All functions take saved labels and predictions, so any framework can be used for training.
"""
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

from .metrics import auroc, macro_f1
from .resampling import cluster_bootstrap, image_bootstrap, percentile_interval


def _as_list(preds):
    return list(preds) if isinstance(preds, (list, tuple)) else [np.asarray(preds)]


def pooled_optimism(y, preds, reference, groups, n_classes, metric=macro_f1, n_boot=1000, seed=1):
    """P1. Delta_M = M(T) - M(T_S), with both scores computed inside the same cluster resample.

    preds      predicted labels, or a list with one array per training seed (scores are averaged over seeds)
    reference  boolean mask of the reference stratum S (e.g. biopsy-confirmed images)
    groups     cluster identifier per image (e.g. lesion or patient)
    """
    y, ref, preds = np.asarray(y), np.asarray(reference, bool), _as_list(preds)

    def score(ix):
        return float(np.mean([metric(y[ix], p[ix], n_classes) for p in preds]))

    everything = np.arange(len(y))
    pooled, stratum = score(everything), score(everything[ref])
    draws = [score(ix) - score(ix[ref[ix]]) for ix in cluster_bootstrap(groups, n_boot, seed) if ref[ix].any()]
    lo, hi = percentile_interval(draws)
    return dict(pooled=pooled, stratum=stratum, optimism=pooled - stratum, ci_low=lo, ci_high=hi)


def paired_difference(y, preds_a, preds_b, groups, n_classes, metric=macro_f1, n_boot=1000, seed=2):
    """Paired cluster-bootstrap difference M(a) - M(b); apply ``holm`` to p_value over the family."""
    y, a, b = np.asarray(y), _as_list(preds_a), _as_list(preds_b)

    def diff(ix):
        return float(np.mean([metric(y[ix], p[ix], n_classes) for p in a])
                     - np.mean([metric(y[ix], p[ix], n_classes) for p in b]))

    d = np.array([diff(ix) for ix in cluster_bootstrap(groups, n_boot, seed)])
    lo, hi = percentile_interval(d)
    p = min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d)))
    return dict(difference=diff(np.arange(len(y))), ci_low=lo, ci_high=hi, p_value=float(p),
                min_detectable_difference=float(2.8 * d.std()))


def operating_point_transport(val_score, val_positive, val_reference, test_score, test_positive, test_reference,
                              specificity=0.90):
    """P2. Set the threshold on pooled or on reference-stratum validation negatives; read it on the test strata."""
    vs, vp, vr = np.asarray(val_score), np.asarray(val_positive, bool), np.asarray(val_reference, bool)
    ts, tp, tr = np.asarray(test_score), np.asarray(test_positive, bool), np.asarray(test_reference, bool)
    rows = []
    for source, neg in (("pooled", ~vp), ("reference", ~vp & vr)):
        tau = float(np.quantile(vs[neg], specificity))
        for stratum, mask in (("all", np.ones(len(ts), bool)), ("reference", tr)):
            spec = float((ts[mask & ~tp] <= tau).mean())
            sens = float((ts[mask & tp] > tau).mean())
            rows.append(dict(threshold_from=source, test_stratum=stratum, threshold=tau, specificity=spec,
                             sensitivity=sens, transport_gap=spec - specificity))
    return rows


def size_matched_direction(y_ab, score_ab, y_ba, score_ba, n_boot=2000, seed=3):
    """P3. D(n) = AUROC(A->B) - AUROC(B->A), both trained on n labelled source images (independent test sets)."""
    y1, s1, y2, s2 = map(np.asarray, (y_ab, score_ab, y_ba, score_ba))
    a = [auroc(y1[ix] == 1, s1[ix]) for ix in image_bootstrap(y1, n_boot, seed)]
    b = [auroc(y2[ix] == 1, s2[ix]) for ix in image_bootstrap(y2, n_boot, seed + 1)]
    n = min(len(a), len(b))
    draws = np.array(a[:n]) - np.array(b[:n])
    lo, hi = percentile_interval(draws)
    first, second = auroc(y1 == 1, s1), auroc(y2 == 1, s2)
    return dict(auroc_ab=first, auroc_ba=second, difference=first - second,
                bootstrap_mean=float(draws.mean()), ci_low=lo, ci_high=hi)


def loglinear_size_fit(n_source, auroc_values):
    """P3. AUROC(n) = a + beta ln(n), fitted over the individual runs."""
    f = stats.linregress(np.log(np.asarray(n_source, float)), np.asarray(auroc_values, float))
    return dict(intercept=float(f.intercept), slope=float(f.slope), r=float(f.rvalue), p_value=float(f.pvalue))


def _bacc(y, pred):
    return 0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean())


def _best_threshold(y, z):
    order = np.sort(z)
    cand = np.unique(np.concatenate([[0.0], (order[1:] + order[:-1]) / 2]))
    score = [_bacc(y, z > c) - 1e-6 * abs(c) for c in cand]
    return float(cand[int(np.argmax(score))])


def _fit_intercept(y, z):
    def nll(b):
        return -np.mean(np.where(y == 1, -np.logaddexp(0, -(z + b)), -np.logaddexp(0, z + b)))
    return float(minimize_scalar(nll, bounds=(-8, 8), method="bounded").x)


def recalibration_budget(y, logit, budgets=(0, 2, 4, 10, 20, 50, 100), n_draws=200, seed=0):
    """P4. Balanced accuracy and recovered share R(k) after correction with k labelled target images.

    The k images (k/2 per class) are removed before scoring. B* uses the best threshold on all target labels: it is an
    in-sample upper reference and is not deployable. R(k) is unstable when B* - B0 is small.
    """
    y, z, rng = np.asarray(y), np.asarray(logit, float), np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    b0, best = _bacc(y, z > 0), max(_bacc(y, z >= c) for c in np.unique(z))
    rows = []
    for k in budgets:
        if k == 0:
            rows += [dict(rule=r, k=0, balanced_accuracy=float(b0), ci_low=float(b0), ci_high=float(b0), recovery=0.0)
                     for r in ("platt", "intercept", "threshold")]
            continue
        half = k // 2
        if half < 1 or half >= min(len(pos), len(neg)):
            raise ValueError(f"budget k={k} needs k/2 images per class and must leave test images in both classes")
        got = {"platt": [], "intercept": [], "threshold": []}
        for _ in range(n_draws):
            lab = np.concatenate([rng.choice(pos, half, False), rng.choice(neg, half, False)])
            rest = np.setdiff1d(np.arange(len(y)), lab)
            zl, yl, zr, yr = z[lab], y[lab], z[rest], y[rest]
            platt = LogisticRegression(C=1.0, max_iter=200).fit(zl[:, None], yl)
            got["platt"].append(_bacc(yr, platt.predict(zr[:, None]) == 1))
            got["intercept"].append(_bacc(yr, zr + _fit_intercept(yl, zl) > 0))
            got["threshold"].append(_bacc(yr, zr > _best_threshold(yl, zl)))
        for rule, v in got.items():
            lo, hi = percentile_interval(v)
            rows.append(dict(rule=rule, k=k, balanced_accuracy=float(np.mean(v)), ci_low=lo, ci_high=hi,
                             recovery=float((np.mean(v) - b0) / max(best - b0, 1e-9))))
    return dict(b0=float(b0), best=float(best), rows=rows)
