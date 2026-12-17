"""
compare_results.py — paired comparison of two result folders (same utterances, same conditions).

For every condition present in both folders:
    WER of A, WER of B, B - A in points, 95% CI from an episode (aid) bootstrap of the
    paired difference, relative change, and the change in sub / del / ins.

Input:  two folders written by run_baseline.py, e.g. results/baseline_v2 and results/finetune_top4
Output: printed table, and <B>/compare_vs_<A name>.csv

Usage (from the project root):
    .venv/bin/python scripts/compare_results.py results/baseline_v2 results/finetune_top4
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 10000
SEED = 2026


def main(dir_a, dir_b):
    a_dir, b_dir = Path(dir_a), Path(dir_b)
    conds = sorted({p.stem for p in a_dir.glob("*.csv")} & {p.stem for p in b_dir.glob("*.csv")}
                   - {"summary"} - {p.stem for p in b_dir.glob("compare_vs_*.csv")})
    conds = ["clean"] + [c for c in conds if c != "clean"] if "clean" in conds else conds
    rows = []
    for c in conds:
        a = pd.read_csv(a_dir / f"{c}.csv").set_index("segment_id")
        b = pd.read_csv(b_dir / f"{c}.csv").set_index("segment_id")
        b = b.loc[a.index]                                   # same utterances, same order
        ea = a[["sub", "del", "ins"]].sum(1)
        eb = b[["sub", "del", "ins"]].sum(1)
        n = a["n_ref"]
        # episode bootstrap of the paired WER difference
        g = pd.DataFrame({"aid": a["aid"], "d": eb - ea, "n": n}).groupby("aid").sum()
        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
        d = g["d"].to_numpy()[idx].sum(1) / g["n"].to_numpy()[idx].sum(1) * 100
        lo, hi = np.percentile(d, [2.5, 97.5])
        wa, wb = 100 * ea.sum() / n.sum(), 100 * eb.sum() / n.sum()
        rows.append({"condition": c, "wer_A": round(wa, 2), "wer_B": round(wb, 2),
                     "diff": round(wb - wa, 2), "ci_lo": round(lo, 2), "ci_hi": round(hi, 2),
                     "rel_%": round(100 * (wb - wa) / wa, 1),
                     "d_sub": int(b["sub"].sum() - a["sub"].sum()),
                     "d_del": int(b["del"].sum() - a["del"].sum()),
                     "d_ins": int(b["ins"].sum() - a["ins"].sum()),
                     "improved": int((eb < ea).sum()), "worse": int((eb > ea).sum())})
    out = pd.DataFrame(rows)
    print(f"A = {a_dir}   B = {b_dir}   (diff = B - A, negative is better)")
    print(out.to_string(index=False))
    out.to_csv(b_dir / f"compare_vs_{a_dir.name}.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
