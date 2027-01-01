"""End-to-end check of scripts/evaluate.py on simulated runs."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).parents[1] / "scripts" / "evaluate.py"


def save(path, n_val, n_test, classes, strata, seed, effect):
    rng = np.random.default_rng(seed)

    def part(n):
        y = np.arange(n) % classes
        return y, 2.0 * effect * np.eye(classes)[y] + rng.normal(size=(n, classes)), np.where(y < 4, rng.integers(0, strata, n), 0)

    (vy, vz, vs), (ty, tz, ts) = part(n_val), part(n_test)
    np.savez(path, val_logits=vz, val_y=vy, val_stratum=vs, test_logits=tz, test_y=ty, test_stratum=ts,
             test_group=np.arange(n_test).astype(str))


def test_all_tables_are_written(tmp_path, monkeypatch):
    ham, chest, out = tmp_path / "ham", tmp_path / "chest", tmp_path / "out"
    ham.mkdir(), chest.mkdir()
    for s in range(2):
        for v, e in (("erm", 1.0), ("vera", 0.9)):
            save(ham / f"{v}__net__s{s}.npz", 140, 210, 7, 3, s, e)
        for name, n in (("s2m", 138), ("m2s", 300)):
            save(chest / f"{name}__erm__net__s{s}.npz", 40, n, 2, 1, s, 1.0)
        for n in (40, 138, 400):
            save(chest / f"s2m_n{n}_r{s}__erm__net__s{s}.npz", 40, 138, 2, 1, s, 0.3 + n / 600)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--ham", str(ham), "--chest", str(chest), "--out", str(out)])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    rows = {f.stem: len(pd.read_csv(f)) for f in out.glob("*.csv")}
    assert rows == {"p1_pooled_optimism": 2, "p2_operating_point": 8, "variants_vs_erm": 1,
                    "p3_size_matched_direction": 1, "p3_size_fit": 1, "p4_recalibration_budget": 42}
