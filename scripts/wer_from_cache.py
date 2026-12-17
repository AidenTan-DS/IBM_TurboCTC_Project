"""
wer_from_cache.py — greedy WER per condition from a log-prob cache, optionally vs. a second cache.

No model, audio or GPU needed (no torch): works on a laptop. Uses the greedy text stored by
cache_logprobs.py and the project's normalizer (src/normalize.py), so the numbers match
run_baseline.py with the repeated-word fix.

Input:   data/cache/<name>/<set>/   (from cache_logprobs.py)
Output:  printed table; with --vs also the paired difference B - A with a 95% CI from an
         episode (aid) bootstrap, and how many utterances got better / worse.
         --save writes the table as CSV.

Usage (from the project root):
    python scripts/wer_from_cache.py data/cache/base/dev
    python scripts/wer_from_cache.py data/cache/base/dev --vs data/cache/lora16_xs/dev
    python scripts/wer_from_cache.py data/cache/base/test --conds clean babble_5dB babble_0dB
"""
import argparse
import json
import sys
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.normalize import normalize_hyp, normalize_ref

N_BOOT = 10000
SEED = 2026


def errors(ref, hyp):
    """(substitutions, deletions, insertions, reference words) of one utterance (normalized text)."""
    r, h = ref.split(), hyp.split()
    if not r:
        return 0, 0, len(h), 0
    if not h:
        return 0, len(r), 0, len(r)
    o = jiwer.process_words(ref, hyp)
    return o.substitutions, o.deletions, o.insertions, len(r)


def score(folder, cond):
    m = pd.read_csv(Path(folder) / f"{cond}.csv", keep_default_na=False)
    e = [errors(normalize_ref(r), normalize_hyp(h)) for r, h in zip(m.ref, m.greedy)]
    m[["sub", "del", "ins", "n_ref"]] = e
    m["err"] = m["sub"] + m["del"] + m["ins"]
    return m.set_index("segment_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", help="cache folder A, e.g. data/cache/base/dev")
    ap.add_argument("--vs", default=None, help="cache folder B to compare with A")
    ap.add_argument("--conds", nargs="+", default=None, help="default: every condition in A")
    ap.add_argument("--save", default=None, help="write the table to this CSV")
    args = ap.parse_args()

    if args.vs:   # caches made in different precisions (bf16 vs fp32) differ slightly even for the same model
        dt = [json.load(open(Path(f) / "info.json")).get("dtype") for f in (args.cache, args.vs)]
        if dt[0] != dt[1]:
            print(f"WARNING: A was made in {dt[0]}, B in {dt[1]}; part of the difference is precision, "
                  f"not the model. Re-cache A with the same --precision as B.\n")
    conds = args.conds or sorted(p.stem for p in Path(args.cache).glob("*.npz"))
    conds = (["clean"] if "clean" in conds else []) + [c for c in conds if c != "clean"]
    rows = []
    for c in conds:
        a = score(args.cache, c)
        n = a.n_ref.sum()
        row = {"condition": c, "wer_A": 100 * a.err.sum() / n,
               "sub_A": int(a["sub"].sum()), "del_A": int(a["del"].sum()), "ins_A": int(a["ins"].sum())}
        if args.vs:
            if not (Path(args.vs) / f"{c}.csv").exists():
                continue
            b = score(args.vs, c).loc[a.index]
            g = pd.DataFrame({"aid": a.aid, "d": b.err - a.err, "n": a.n_ref}).groupby("aid").sum()
            idx = np.random.default_rng(SEED).integers(0, len(g), size=(N_BOOT, len(g)))
            boot = 100 * g.d.to_numpy()[idx].sum(1) / g.n.to_numpy()[idx].sum(1)
            row.update({"wer_B": 100 * b.err.sum() / n, "diff": 100 * (b.err.sum() - a.err.sum()) / n,
                        "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
                        "d_del": int(b["del"].sum() - a["del"].sum()),
                        "better": int((b.err < a.err).sum()), "worse": int((b.err > a.err).sum())})
        rows.append(row)
    out = pd.DataFrame(rows).round(2)
    print(f"A = {args.cache}" + (f"   B = {args.vs}   (diff = B - A, negative is better)" if args.vs else ""))
    print(out.to_string(index=False))
    if args.save:
        out.to_csv(args.save, index=False)


if __name__ == "__main__":
    main()
