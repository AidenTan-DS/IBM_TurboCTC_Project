"""
diagnose_nbest.py — RQ2 pre-check: how much room is there for an external LM?

Two diagnostics that need no language model:

  1. Oracle WER of the N-best list.
     Run CTC prefix beam search (no LM) and keep the top-N hypotheses. For each
     utterance pick the hypothesis closest to the reference. If oracle WER is far
     below greedy WER, the right answer is often in the beam and an LM *could*
     pick it. If oracle ~= greedy, no rescoring / LM can help much.
  2. Peakiness of the CTC posteriors.
     Per frame: top-1 probability, blank probability, entropy. "Peaky" means most
     frames have top-1 > 0.99, i.e. the model leaves no alternatives in the beam.

Input:
    - configs/model.yaml                      model id + pinned revision
    - configs/giga_test_subset.csv            clean manifest   (audio in data/giga_test_subset/)
    - data/noisy/<condition>/manifest.csv     noisy manifests  (from make_noisy.py)
    - results/baseline/<condition>.csv        greedy results, only to check that
                                              our greedy output matches them
      (decoding uses group_tokens=False, so a real repeated word such as "on on" is kept;
       results/baseline/ was made before that fix, so a few utterances (~1%) no longer match)

Output (in results/diagnostics/, or results/diagnostics_test/ with --limit;
        results/baseline/ is never touched):
    - <condition>.csv    one row per utterance:
          segment_id, aid, source, n_ref,
          greedy_err, greedy_del          errors of greedy decoding
          beam1_err                       errors of the beam search 1-best
          oracle{N}_err                   errors of the best of the top-N hypotheses
          n_distinct                      distinct normalized texts in the N-best
          frac_top1_099, frac_top1_09     share of frames with top-1 prob > 0.99 / > 0.9
          frac_blank                      share of frames whose argmax is blank
          mean_entropy                    mean per-frame entropy (nats)
          nb_top1, nb_top2                mean top-1 / top-2 prob on non-blank frames
          greedy_matches_baseline         True if greedy text == results/baseline hyp
    - <condition>_nbest.jsonl   the N-best texts + scores per utterance (for inspection)
    - summary.csv        one row per condition: greedy / beam-1 / oracle@N WER,
                         oracle gain with an episode-bootstrap 95% CI, peakiness stats

Usage (from the project root; GPU recommended, beam search runs on CPU):
    .venv/bin/python scripts/diagnose_nbest.py --limit 5                    # quick test
    .venv/bin/python scripts/diagnose_nbest.py                              # all 11 conditions
    .venv/bin/python scripts/diagnose_nbest.py --conds clean babble_5dB --beam 64
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from transformers import AutoModelForCTC, AutoProcessor

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.normalize import normalize_hyp, normalize_ref

# ---- Settings ----
CLEAN_MANIFEST = Path("configs/giga_test_subset.csv")
CLEAN_DIR = Path("data/giga_test_subset")
NOISY_DIR = Path("data/noisy")
BASELINE_DIR = Path("results/baseline")
OUT_DIR = Path("results/diagnostics")
BLANK_ID = 0
N_BOOT = 1000            # bootstrap resamples (over episodes) for the oracle-gain CI
SEED = 42

ap = argparse.ArgumentParser()
ap.add_argument("--conds", nargs="+", default=None, help="default: clean + every folder in data/noisy")
ap.add_argument("--limit", type=int, default=None, help="only the first N utterances per source")
ap.add_argument("--beam", type=int, default=32, help="beam size (= size of the N-best list)")
ap.add_argument("--report-n", nargs="+", type=int, default=[1, 4, 16, 32],
                help="report oracle WER for these N (values > beam are dropped)")
ap.add_argument("--token-min-logp", type=float, default=-8.0,
                help="per frame, ignore tokens with log-prob below this (blank is always kept)")
ap.add_argument("--max-cand", type=int, default=16, help="per frame, consider at most this many tokens")
args = ap.parse_args()

report_n = sorted({n for n in args.report_n if n <= args.beam})
if args.limit:                    # quick tests never overwrite the full results
    OUT_DIR = Path("results/diagnostics_test")
conds = args.conds or ["clean"] + sorted(p.name for p in NOISY_DIR.iterdir() if p.is_dir())

# ---- 1. Load model (pinned revision) ----
cfg = yaml.safe_load(open("configs/model.yaml"))
processor = AutoProcessor.from_pretrained(cfg["model_id"], revision=cfg["revision"])
model = AutoModelForCTC.from_pretrained(cfg["model_id"], revision=cfg["revision"], device_map="auto").eval()
tok = processor.tokenizer
SR = processor.feature_extractor.sampling_rate


def load_condition(cond):
    """Return (manifest DataFrame, audio folder) for a condition name."""
    if cond == "clean":
        return pd.read_csv(CLEAN_MANIFEST), CLEAN_DIR
    return pd.read_csv(NOISY_DIR / cond / "manifest.csv"), NOISY_DIR / cond


def log_probs(audio):
    """CTC log-probabilities of one utterance as a (frames, vocab) float32 numpy array."""
    inputs = processor(audio, sampling_rate=SR, return_tensors="pt").to(model.device, dtype=model.dtype)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    return logits.float().log_softmax(-1).cpu().numpy()


def greedy(lp):
    """Greedy CTC decode (same rule as run_baseline.py): argmax, collapse repeats, drop blanks."""
    ids = lp.argmax(-1).tolist()
    return [t for i, t in enumerate(ids) if t != BLANK_ID and (i == 0 or t != ids[i - 1])]


NEG_INF = float("-inf")


def lae(a, b):
    """log(exp(a) + exp(b)), safe for -inf."""
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


def prefix_beam_search(lp, beam):
    """CTC prefix beam search without an LM.

    lp: (T, V) log-probs. Returns a list of (token_id_tuple, log_score), best first.
    Each prefix keeps two scores: ending in blank (pb) and ending in a non-blank (pnb),
    so that "a a" (needs a blank in between) and "a" (repeat) are handled correctly.
    """
    beams = {(): (0.0, NEG_INF)}
    k = min(args.max_cand, lp.shape[1])
    for row in lp:
        # Candidate tokens for this frame: top-k above the threshold, plus blank.
        top = np.argpartition(row, -k)[-k:]
        cand = [int(c) for c in top if row[c] >= args.token_min_logp and c != BLANK_ID]
        p_blank = float(row[BLANK_ID])
        p_cand = [float(row[c]) for c in cand]

        nxt = defaultdict(lambda: [NEG_INF, NEG_INF])
        for prefix, (pb, pnb) in beams.items():
            ptot = lae(pb, pnb)
            # 1) emit blank: prefix unchanged, now ends in blank
            e = nxt[prefix]
            e[0] = lae(e[0], ptot + p_blank)
            last = prefix[-1] if prefix else None
            for c, p in zip(cand, p_cand):
                if c == last:
                    # 2a) repeat of the last token without blank: collapses into same prefix
                    e = nxt[prefix]
                    e[1] = lae(e[1], pnb + p)
                    # 2b) same token after a blank: a new token
                    e = nxt[prefix + (c,)]
                    e[1] = lae(e[1], pb + p)
                else:
                    # 3) a different token: extend the prefix
                    e = nxt[prefix + (c,)]
                    e[1] = lae(e[1], ptot + p)
        best = sorted(nxt.items(), key=lambda kv: lae(*kv[1]), reverse=True)[:beam]
        beams = {pfx: tuple(sc) for pfx, sc in best}
    return [(pfx, lae(*sc)) for pfx, sc in sorted(beams.items(), key=lambda kv: lae(*kv[1]), reverse=True)]


def word_errors(ref_n, hyp_n):
    """(total errors, deletions) of normalized hyp vs normalized ref; handles empty strings."""
    r, h = ref_n.split(), hyp_n.split()
    if not r:
        return len(h), 0
    if not h:
        return len(r), len(r)
    o = jiwer.process_words(ref_n, hyp_n)
    return o.substitutions + o.deletions + o.insertions, o.deletions


def peakiness(lp):
    """Per-utterance posterior statistics (see header)."""
    p = np.exp(lp)
    top2 = np.sort(p, axis=-1)[:, -2:]            # [:, 1] = top-1, [:, 0] = top-2
    top1 = top2[:, 1]
    nonblank = lp.argmax(-1) != BLANK_ID
    ent = -(p * lp).sum(-1)                        # lp may be very negative but finite
    return {
        "n_frames": len(lp),
        "frac_top1_099": float((top1 > 0.99).mean()),
        "frac_top1_09": float((top1 > 0.9).mean()),
        "frac_blank": float((~nonblank).mean()),
        "mean_entropy": float(ent.mean()),
        "nb_top1": float(top1[nonblank].mean()) if nonblank.any() else float("nan"),
        "nb_top2": float(top2[nonblank, 0].mean()) if nonblank.any() else float("nan"),
        "n_nonblank": int(nonblank.sum()),
    }


def episode_bootstrap(df, col_a, col_b):
    """95% CI of (WER_a - WER_b) in points, resampling episodes (aid) with replacement."""
    g = df.groupby("aid")[[col_a, col_b, "n_ref"]].sum().to_numpy(dtype=float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
    s = g[idx].sum(1)                                # (N_BOOT, 3)
    d = 100 * (s[:, 0] - s[:, 1]) / s[:, 2]
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


# ---- 2. Run every condition ----
OUT_DIR.mkdir(parents=True, exist_ok=True)
summary = []
for cond in conds:
    manifest, audio_dir = load_condition(cond)
    if args.limit:                                   # first N per source, so both sources appear
        manifest = manifest.groupby("source").head(args.limit)
    base_path = BASELINE_DIR / f"{cond}.csv"
    base_hyp = pd.read_csv(base_path).set_index("segment_id")["hyp"] if base_path.exists() else None

    rows = []
    with open(OUT_DIR / f"{cond}_nbest.jsonl", "w") as fj:
        for i, r in enumerate(manifest.to_dict("records")):
            audio, sr = sf.read(audio_dir / f"{r['segment_id']}.wav", dtype="float32")
            assert sr == SR, f"{r['segment_id']}: {sr} Hz"
            lp = log_probs(audio)
            ref_n = normalize_ref(r["text"])

            g_text = tok.decode(greedy(lp), skip_special_tokens=True, group_tokens=False)
            g_err, g_del = word_errors(ref_n, normalize_hyp(g_text))

            nbest = prefix_beam_search(lp, args.beam)
            texts = [tok.decode(list(ids), skip_special_tokens=True, group_tokens=False) for ids, _ in nbest]
            norms = [normalize_hyp(t) for t in texts]
            errs = [word_errors(ref_n, h)[0] for h in norms]

            row = {"segment_id": r["segment_id"], "aid": r["aid"], "source": r["source"],
                   "n_ref": len(ref_n.split()), "greedy_err": g_err, "greedy_del": g_del,
                   "beam1_err": errs[0]}
            for n in report_n:
                row[f"oracle{n}_err"] = min(errs[:n])
            row["n_distinct"] = len(set(norms))
            row.update(peakiness(lp))
            row["greedy_matches_baseline"] = (
                bool(base_hyp is not None and r["segment_id"] in base_hyp.index
                     and str(base_hyp[r["segment_id"]]) == g_text))
            rows.append(row)

            fj.write(json.dumps({"segment_id": r["segment_id"], "ref_norm": ref_n,
                                 "greedy": g_text,
                                 "nbest": [{"text": t, "logp": round(s, 3), "err": e}
                                           for t, (_, s), e in zip(texts, nbest, errs)]},
                                ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(f"  {cond}: {i + 1}/{len(manifest)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"{cond}.csv", index=False)

    # ---- 3. Condition summary ----
    n_ref = df["n_ref"].sum()
    s = {"condition": cond, "n_utts": len(df),
         "greedy_wer": 100 * df["greedy_err"].sum() / n_ref,
         "beam1_wer": 100 * df["beam1_err"].sum() / n_ref}
    for n in report_n:
        s[f"oracle{n}_wer"] = 100 * df[f"oracle{n}_err"].sum() / n_ref
    n_max = report_n[-1]
    s[f"gain{n_max}"] = s["greedy_wer"] - s[f"oracle{n_max}_wer"]
    s[f"gain{n_max}_lo"], s[f"gain{n_max}_hi"] = episode_bootstrap(df, "greedy_err", f"oracle{n_max}_err")
    s["frac_utts_improvable"] = float((df[f"oracle{n_max}_err"] < df["greedy_err"]).mean())
    s["mean_n_distinct"] = df["n_distinct"].mean()
    w = df["n_frames"]                               # frame-weighted averages
    for c in ["frac_top1_099", "frac_top1_09", "frac_blank", "mean_entropy"]:
        s[c] = (df[c] * w).sum() / w.sum()
    wn = df["n_nonblank"]
    for c in ["nb_top1", "nb_top2"]:
        s[c] = (df[c].fillna(0) * wn).sum() / wn.sum()
    s["greedy_matches_baseline"] = f"{df['greedy_matches_baseline'].sum()}/{len(df)}"
    summary.append(s)
    print(f"{cond:14s} greedy {s['greedy_wer']:5.2f}  beam1 {s['beam1_wer']:5.2f}  "
          f"oracle@{n_max} {s[f'oracle{n_max}_wer']:5.2f}  "
          f"top1>0.99 {100 * s['frac_top1_099']:4.1f}%  match {s['greedy_matches_baseline']}", flush=True)

# ---- 4. Save summary table (merged with earlier runs of other conditions) ----
summ = pd.DataFrame(summary).round(4)
summ_path = OUT_DIR / "summary.csv"
if summ_path.exists() and not args.limit:
    old = pd.read_csv(summ_path)
    summ = pd.concat([old[~old.condition.isin(summ.condition)], summ], ignore_index=True)
summ.to_csv(summ_path, index=False)
print(summ.to_string(index=False))
