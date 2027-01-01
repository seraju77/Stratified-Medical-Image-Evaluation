"""Metrics used by the protocol. Everything here is plain NumPy/SciPy."""
import numpy as np
from scipy import stats


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits, y):
    """Grid search for the temperature that minimises the validation negative log-likelihood."""
    y = np.asarray(y)
    grid = np.exp(np.linspace(np.log(0.3), np.log(5), 80))
    nll = [-np.log(softmax(logits / t)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def auroc(positive, score):
    """Rank-based AUROC; ties receive their average rank."""
    positive = np.asarray(positive).astype(bool)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(score)
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _per_class(y, pred, n_classes):
    cm = np.bincount(np.asarray(y) * n_classes + np.asarray(pred), minlength=n_classes ** 2)
    cm = cm.reshape(n_classes, n_classes).astype(float)
    tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    f1 = 2 * tp / np.maximum(support + predicted, 1)
    recall = tp / np.maximum(support, 1)
    return f1, recall, support > 0


def macro_f1(y, pred, n_classes):
    """Unweighted mean F1 over the classes that are present in ``y``."""
    f1, _, present = _per_class(y, pred, n_classes)
    return float(f1[present].mean())


def balanced_accuracy(y, pred, n_classes=2):
    """Unweighted mean recall over the classes that are present in ``y``."""
    _, recall, present = _per_class(y, pred, n_classes)
    return float(recall[present].mean())


def sensitivity_at_specificity(positive, score, specificity=0.90):
    positive, score = np.asarray(positive).astype(bool), np.asarray(score)
    return float((score[positive] > np.quantile(score[~positive], specificity)).mean())


def ece(y, prob, bins=10):
    """Expected calibration error of the top-label confidence, equal-width bins."""
    conf, correct = prob.max(1), prob.argmax(1) == np.asarray(y)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(correct[b == i].mean() - conf[b == i].mean()) * (b == i).mean()
                     for i in range(bins) if (b == i).any()))
