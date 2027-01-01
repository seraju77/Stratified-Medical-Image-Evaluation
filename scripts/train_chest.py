"""Train the chest-radiograph settings, including the Shenzhen size-control subsets."""
import argparse
from pathlib import Path

from vera.data import load_chest
from vera.train import train_run

SETTINGS = ["pooled", "within_shenzhen", "within_montgomery", "s2m", "m2s"]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="folder with the Shenzhen and Montgomery CXR_png folders")
    p.add_argument("--out", default="runs/chest")
    p.add_argument("--variants", nargs="+", default=["erm"], choices=["erm", "cutmix", "clmix"])
    p.add_argument("--backbones", nargs="+", default=["convnext_tiny", "resnet50"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--skip-size-control", action="store_true")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    data = load_chest(a.data)
    jobs = [(s, v, b, seed) for seed in a.seeds for b in a.backbones for s in SETTINGS for v in a.variants]
    if not a.skip_size_control:  # subset r is trained with seed r
        jobs += [(f"s2m_n{n}_r{r}", "erm", b, r) for n in (40, 138, 400) for r in range(3) for b in a.backbones]
    for setting, variant, backbone, seed in jobs:
        f = Path(a.out) / f"{setting}__{variant}__{backbone}__s{seed}.npz"
        if f.exists():
            continue
        print(f.stem)
        train_run(data[setting], variant, backbone, seed, f, a.device)
