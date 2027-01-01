"""Train the HAM10000 variants. Finished runs are skipped, so the script can be stopped and resumed."""
import argparse
from pathlib import Path

from vera.data import load_ham10000
from vera.method import VARIANTS
from vera.train import train_run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="folder that contains HAM10000_metadata.csv and the images")
    p.add_argument("--out", default="runs/ham10000")
    p.add_argument("--variants", nargs="+", default=["erm", "vera"], choices=list(VARIANTS))
    p.add_argument("--backbones", nargs="+", default=["convnext_tiny"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    data = load_ham10000(a.data)
    for seed in a.seeds:
        for backbone in a.backbones:
            for variant in a.variants:
                f = Path(a.out) / f"{variant}__{backbone}__s{seed}.npz"
                if f.exists():
                    continue
                print(f.stem)
                train_run(data, variant, backbone, seed, f, a.device)
