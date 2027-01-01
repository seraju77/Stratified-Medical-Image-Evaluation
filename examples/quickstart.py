"""The protocol on synthetic predictions: no dataset, no GPU, a few seconds on a laptop."""
import numpy as np

from strateval import operating_point_transport, pooled_optimism, recalibration_budget, size_matched_direction

rng = np.random.default_rng(0)


def skin_like(n):
    """Binary task in which every positive is biopsy-confirmed and the follow-up negatives are easy."""
    biopsy = rng.random(n) < 0.55
    y = (biopsy & (rng.random(n) < 0.4)).astype(int)
    score = np.where(y == 1, 1.5, np.where(biopsy, 0.0, -2.0)) + rng.normal(size=n)
    return y, biopsy, score


y, biopsy, s = skin_like(2000)
yv, bv, sv = skin_like(1000)
lesion = np.repeat(np.arange(1000), 2)

r = pooled_optimism(y, (s > 0.75).astype(int), biopsy, lesion, n_classes=2)
print(f"P1  pooled {r['pooled']:.3f}  biopsy {r['stratum']:.3f}  "
      f"optimism {r['optimism']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")

for row in operating_point_transport(sv, yv == 1, bv, s, y == 1, biopsy):
    print(f"P2  threshold from {row['threshold_from']:9s}  test {row['test_stratum']:9s}  "
          f"specificity {row['specificity']:.3f}  sensitivity {row['sensitivity']:.3f}")

ya, yb = rng.integers(0, 2, 140), rng.integers(0, 2, 660)
za, zb = 2.4 * ya - 1.2 + rng.normal(size=140), 2.4 * yb + 0.6 + rng.normal(size=660)
d = size_matched_direction(ya, za, yb, zb, n_boot=500)
print(f"P3  D = {d['difference']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")

p4 = recalibration_budget(yb, zb, n_draws=50)
print(f"P4  B0 {p4['b0']:.3f}  best {p4['best']:.3f}")
for row in p4["rows"]:
    if row["rule"] == "intercept":
        print(f"    k = {row['k']:3d}  balanced accuracy {row['balanced_accuracy']:.3f}  recovered {row['recovery']:+.0%}")
