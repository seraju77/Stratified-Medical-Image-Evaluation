"""CPU checks of the training code on random images: every variant must complete a short run."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from vera.data import HAM_SEVERITY, chest_settings  # noqa: E402
from vera.method import VARIANTS, RouteAdversary, reversal_strength, route_weights  # noqa: E402
from vera.mixing import clmix_target, mix  # noqa: E402
from vera.train import train_run  # noqa: E402


def fake(n, classes, chest):
    rng = np.random.default_rng(n)
    y = np.arange(n) % classes
    r = rng.integers(0, 2, n) if chest else np.where(y < 4, rng.integers(0, 3, n), 0)
    return dict(X=rng.integers(0, 255, (n, 256, 256, 3), dtype=np.uint8), E=np.ones((n, 256, 256), np.uint8), y=y, r=r,
                g=np.arange(n))


def dataset(chest):
    c = 2 if chest else 7
    return dict(n_classes=c, severity=[0, 1] if chest else HAM_SEVERITY, chest=chest,
                evidence="cam" if chest else "mask", train=fake(28, c, chest), val=fake(21, c, chest),
                test=fake(14, c, chest))


def test_route_weights_match_the_study():
    routes = np.array([0] * 535 + [1] * 370 + [2] * 95)
    w = route_weights(routes)
    assert w == pytest.approx([1.695, 0.2, 0.2], abs=0.001)
    assert w[routes].mean() == pytest.approx(1.0)


def test_reversal_schedule_and_gradient_sign():
    assert reversal_strength(0) == 0 and reversal_strength(1) == pytest.approx(0.5, abs=1e-3)
    adv, y, r = RouteAdversary(4, 7), torch.tensor([0, 1]), torch.tensor([0, 1])
    z = torch.randn(2, 4, requires_grad=True)
    g1, = torch.autograd.grad(adv.loss(z, y, r, 1.0), z)
    g2, = torch.autograd.grad(adv.loss(z, y, r, -1.0), z)
    assert torch.allclose(g1, -g2)


def test_clmix_targets_are_distributions():
    sev, n = torch.tensor(HAM_SEVERITY), 64
    t = clmix_target(torch.randint(0, 7, (n,)), torch.randint(0, 7, (n,)), torch.rand(n), torch.rand(n), torch.rand(n),
                     sev, 7)
    assert torch.allclose(t.sum(1), torch.ones(n), atol=1e-4) and (t >= 0).all()


@pytest.mark.parametrize("name", ["cutmix", "clmix"])
def test_mixing_changes_images_and_keeps_targets_valid(name):
    torch.manual_seed(0)
    x, y = torch.rand(8, 3, 224, 224), torch.arange(8) % 7
    xm, t = mix(name, x, torch.ones(8, 1, 224, 224), y, 7, torch.tensor(HAM_SEVERITY), prob=1.0)
    assert xm.shape == x.shape and not torch.equal(xm, x)
    assert torch.allclose(t.sum(1), torch.ones(8), atol=1e-4)


def test_chest_settings_do_not_leak():
    site, rng = np.array([0] * 662 + [1] * 138), np.random.default_rng(0)
    plan = chest_settings(rng.integers(0, 2, 800), site)
    assert len(plan) == 14
    assert [len(x) for x in plan["m2s"]] == [117, 21, 662] and [len(x) for x in plan["s2m_n138_r0"]] == [117, 21, 138]
    for tr, va, te in plan.values():
        assert not (set(tr) & set(te) or set(va) & set(te) or set(tr) & set(va))


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_ham_variants_run(variant, tmp_path):
    f = tmp_path / "run.npz"
    train_run(dataset(False), variant, "resnet10t", 0, f, "cpu", False, (7, 1, 0.5), False)
    assert np.isfinite(np.load(f)["test_logits"]).all()


@pytest.mark.parametrize("backbone", ["resnet10t", "vit_tiny_patch16_224"])
def test_chest_clmix_runs(backbone, tmp_path):
    f = tmp_path / "run.npz"
    train_run(dataset(True), "clmix", backbone, 0, f, "cpu", False, (14, 3, 0.1), False)
    assert np.load(f)["test_logits"].shape == (14, 2)
