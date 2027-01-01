import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from strateval import (auroc, balanced_accuracy, cluster_bootstrap, holm, macro_f1, operating_point_transport,
                       paired_difference, pooled_optimism, recalibration_budget, size_matched_direction)

rng = np.random.default_rng(0)


def test_metrics_match_scikit_learn():
    y, p, s = rng.integers(0, 7, 500), rng.integers(0, 7, 500), np.round(rng.normal(size=500), 1)
    assert macro_f1(y, p, 7) == pytest.approx(f1_score(y, p, average="macro"))
    assert balanced_accuracy(y, p, 7) == pytest.approx(balanced_accuracy_score(y, p))
    assert auroc(y == 1, s) == pytest.approx(roc_auc_score(y == 1, s))


def test_holm_known_values():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_cluster_bootstrap_keeps_clusters_whole():
    g = np.repeat(np.arange(20), 3)
    for ix in cluster_bootstrap(g, 20):
        assert (np.bincount(g[ix], minlength=20) % 3 == 0).all()


def test_no_optimism_when_the_stratum_is_everything():
    y, p = rng.integers(0, 3, 200), rng.integers(0, 3, 200)
    r = pooled_optimism(y, p, np.ones(200, bool), np.arange(200), 3, n_boot=50)
    assert r["optimism"] == r["ci_low"] == r["ci_high"] == 0


def test_identical_models_do_not_differ():
    y, p = rng.integers(0, 3, 200), rng.integers(0, 3, 200)
    r = paired_difference(y, p, p, np.arange(200), 3, n_boot=50)
    assert r["difference"] == 0 and r["p_value"] == 1


def test_specificity_gap_follows_the_decomposition():
    n = 4000
    ref = rng.random(n) < 0.5
    y = (ref & (rng.random(n) < 0.3)).astype(int)
    s = np.where(y == 1, 2.0, np.where(ref, 0.0, -2.0)) + rng.normal(size=n)
    rows = {(r["threshold_from"], r["test_stratum"]): r
            for r in operating_point_transport(s, y == 1, ref, s, y == 1, ref)}
    pooled, stratum = rows["pooled", "all"], rows["pooled", "reference"]
    tau, neg = pooled["threshold"], y == 0
    share, other = (neg & ~ref).sum() / neg.sum(), (s[neg & ~ref] <= tau).mean()
    assert pooled["specificity"] - stratum["specificity"] == pytest.approx(share * (other - stratum["specificity"]))
    assert pooled["sensitivity"] == stratum["sensitivity"]  # every positive lies in the reference stratum
    assert rows["reference", "reference"]["specificity"] == pytest.approx(0.90, abs=0.01)


def test_direction_is_antisymmetric():
    y1, y2 = np.tile([0, 1], 60), np.tile([0, 1], 80)
    s1, s2 = y1 + rng.normal(size=120), 2 * y2 + rng.normal(size=160)
    a, b = size_matched_direction(y1, s1, y2, s2, 100), size_matched_direction(y2, s2, y1, s1, 100)
    assert a["difference"] == pytest.approx(-b["difference"])


def test_recalibration_recovers_a_pure_shift():
    y = np.tile([0, 1], 400)
    z = 4 * y - 2 + rng.normal(size=800) + 2.5
    r = recalibration_budget(y, z, budgets=(0, 20), n_draws=40)
    shift = next(v for v in r["rows"] if v["rule"] == "intercept" and v["k"] == 20)
    assert shift["recovery"] > 0.8
    with pytest.raises(ValueError):
        recalibration_budget(y[:10], z[:10], budgets=(20,))
