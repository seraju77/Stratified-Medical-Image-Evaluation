"""The components of VERA: route weights, gradient reversal and the class-conditional route adversary."""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLIP = 5.0


@dataclass(frozen=True)
class Variant:
    """One training variant. Every variant changes only the named component relative to ERM."""
    weights: bool = False          # route weights w(r)
    adversary: bool = False        # route adversary behind a gradient-reversal layer
    conditional: bool = False      # adversary output row selected by the true class
    select_on_reference: bool = True   # checkpoint by macro-F1 on reference-route validation images
    eps: float = 0.2               # mixture between the observed and the biopsy distribution
    group_dro: bool = False
    mixing: str | None = None


VARIANTS = {
    "erm": Variant(),
    "cutmix": Variant(mixing="cutmix"),
    "clmix": Variant(mixing="clmix"),
    "gdro": Variant(group_dro=True),
    "dann": Variant(adversary=True),
    "iw": Variant(weights=True),
    "vera": Variant(weights=True, adversary=True, conditional=True),
    "vera_uncond": Variant(weights=True, adversary=True),
    "vera_selall": Variant(weights=True, adversary=True, conditional=True, select_on_reference=False),
    "vera_eps_low": Variant(weights=True, adversary=True, conditional=True, eps=0.05),
    "vera_eps_high": Variant(weights=True, adversary=True, conditional=True, eps=0.5),
}


def route_weights(routes, n_routes=3, eps=0.2, clip=CLIP):
    """w(r) = min{clip, eps + (1 - eps) 1[r = 0] / p(r = 0)}, estimated once on the training set."""
    w = np.full(n_routes, eps, dtype=float)
    w[0] += (1 - eps) / np.mean(np.asarray(routes) == 0)
    return np.minimum(w, clip)


def class_weights(y, n_classes):
    """Square-root inverse-frequency weights with mean one over the training images."""
    count = np.bincount(y, minlength=n_classes).astype(float)
    w = np.sqrt(len(y) / (n_classes * np.maximum(count, 1)))
    return w / (w * count).sum() * count.sum()


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def reversal_strength(progress, maximum=0.5):
    """lambda(t) = max [2 / (1 + exp(-10 t)) - 1], t in [0, 1]."""
    return maximum * (2 / (1 + math.exp(-10 * progress)) - 1)


class RouteAdversary(nn.Module):
    """Two-layer MLP that predicts the route; with ``conditional`` it has one output row per class."""

    def __init__(self, dim, n_classes, n_routes=3, conditional=True, hidden=256):
        super().__init__()
        self.rows, self.n_routes = (n_classes if conditional else 1), n_routes
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, n_routes * self.rows))

    def loss(self, features, y, route, lam):
        out = self.net(_Reverse.apply(features, lam)).view(-1, self.rows, self.n_routes)
        row = y if self.rows > 1 else torch.zeros_like(y)
        return F.cross_entropy(out[torch.arange(len(y), device=y.device), row].float(), route)


class GroupDRO:
    """Exponentiated-gradient group weights over class x route; only groups in the batch are updated."""

    def __init__(self, n_classes, n_routes, device, eta=0.05):
        self.n, self.n_routes, self.eta = n_classes * n_routes, n_routes, eta
        self.q = torch.ones(self.n, device=device) / self.n

    def __call__(self, per_image, y, route):
        g = y * self.n_routes + route
        count = torch.bincount(g, minlength=self.n).float()
        mean = torch.zeros(self.n, device=per_image.device).index_add_(0, g, per_image) / count.clamp(min=1)
        here = count > 0
        with torch.no_grad():
            self.q[here] = self.q[here] * torch.exp(self.eta * mean[here].detach())
            self.q /= self.q.sum()
        return (self.q[here] * mean[here]).sum() / self.q[here].sum()
