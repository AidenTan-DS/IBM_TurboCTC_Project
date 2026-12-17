"""
run_baseline.py — RQ1 baseline: greedy CTC decoding on clean + noisy test conditions.

Input:
    - configs/model.yaml                      model id + pinned revision
    - configs/giga_test_subset.csv            clean manifest   (audio in data/giga_test_subset/)
    - data/noisy/<condition>/manifest.csv     noisy manifests  (from make_noisy.py)

Output (in results/baseline/):
    - <condition>.csv    one row per utterance: ids, ref, hyp (raw + normalized),
                         error counts (sub/del/ins), mean confidence, compute time
    - <condition>.pra    sclite-style alignment per utterance: id, #C #S #D #I,
                         REF / HYP aligned (errors in UPPERCASE, *** = missing), Eval (S/D/I)
    - summary.csv        one row per condition: WER (all / podcast / youtube),
                         sub/del/ins rates, RTF, peak GPU memory

Definitions:
    WER   = (sub + del + ins) / reference words, summed over all utterances (corpus-level)
    RTF   = model compute time / audio duration (batch size 1, after warm-up)
    conf  = mean max softmax probability over frames whose argmax is not blank

Usage (from the project root):
    .venv/bin/python scripts/run_baseline.py                          # clean + all noisy conditions
    .venv/bin/python scripts/run_baseline.py --conds clean babble_5dB  # selected conditions
    .venv/bin/python scripts/run_baseline.py --limit 10               # quick test: 10 per source
    .venv/bin/python scripts/run_baseline.py --out results/baseline_v2           # original model
    .venv/bin/python scripts/run_baseline.py --ckpt data/finetune/top4/best.pt \\
        --out results/finetune_top4                                   # fine-tuned model (finetune.py)

Note (2026-12-14): decoding now passes group_tokens=False to tokenizer.decode. Before, the
tokenizer merged repeated tokens a second time after our own CTC collapse, so a real
repeated word ("on on") became "on". Results written before this fix used the old decoding.
"""
import argparse
import sys
import time
from pathlib import Path

import jiwer
import pandas as pd
import soundfile as sf
import torch
import yaml
from transformers import AutoModelForCTC, AutoProcessor

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.normalize import is_garbage, normalize_hyp, normalize_ref

# ---- Settings ----
CLEAN_MANIFEST = Path("configs/giga_test_subset.csv")
CLEAN_DIR = Path("data/giga_test_subset")
NOISY_DIR = Path("data/noisy")
OUT_DIR = Path("results/baseline")
BLANK_ID = 0
N_WARMUP = 5

ap = argparse.ArgumentParser()
ap.add_argument("--conds", nargs="+", default=None, help="default: clean + every folder in data/noisy")
ap.add_argument("--limit", type=int, default=None, help="only the first N utterances per source")
ap.add_argument("--out", default=str(OUT_DIR), help="output folder (default results/baseline)")
ap.add_argument("--ckpt", default=None, help="fine-tuned weights (best.pt from finetune.py)")
args = ap.parse_args()
OUT_DIR = Path(args.out)

conds = args.conds or ["clean"] + sorted(p.name for p in NOISY_DIR.iterdir() if p.is_dir())

# ---- 1. Load model (pinned revision) ----
cfg = yaml.safe_load(open("configs/model.yaml"))
processor = AutoProcessor.from_pretrained(cfg["model_id"], revision=cfg["revision"])
model = AutoModelForCTC.from_pretrained(cfg["model_id"], revision=cfg["revision"], device_map="auto").eval()
if args.ckpt:                               # fine-tuned layers or LoRA adapters from finetune.py
    sys.path.append(str(Path(__file__).resolve().parent))
    from finetune import load_finetuned
    load_finetuned(model, args.ckpt).eval()
    print(f"loaded fine-tuned weights from {args.ckpt}")
SR = processor.feature_extractor.sampling_rate
CUDA = torch.cuda.is_available()            # CPU also works (slower; RTF not comparable)


def sync():
    """Wait for the GPU to finish, so timings are correct (no-op on CPU)."""
    if CUDA:
        torch.cuda.synchronize()


def load_condition(cond):
    """Return (manifest DataFrame, audio folder) for a condition name."""
    if cond == "clean":
        return pd.read_csv(CLEAN_MANIFEST), CLEAN_DIR
    return pd.read_csv(NOISY_DIR / cond / "manifest.csv"), NOISY_DIR / cond


def transcribe(audio):
    """Greedy CTC decode of one utterance. Returns (text, mean confidence, compute seconds)."""
    inputs = processor(audio, sampling_rate=SR, return_tensors="pt").to(model.device, dtype=model.dtype)
    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    sync()
    elapsed = time.perf_counter() - t0

    probs = logits.float().softmax(-1)
    best_p, ids = probs.max(-1)
    ids = ids.tolist()
    collapsed = [t for i, t in enumerate(ids) if t != BLANK_ID and (i == 0 or t != ids[i - 1])]
    # group_tokens=False: repeats are already collapsed above; the default would merge "on on" -> "on"
    text = processor.tokenizer.decode(collapsed, skip_special_tokens=True, group_tokens=False)
    nonblank = torch.tensor(ids) != BLANK_ID
    conf = best_p[nonblank].mean().item() if nonblank.any() else float("nan")
    return text, conf, elapsed


def align(ref, hyp):
    """Word alignment of normalized ref vs hyp as [(type, ref_words, hyp_words)].

    type is "equal", "substitute", "delete" or "insert"; handles empty strings.
    """
    r, h = ref.split(), hyp.split()
    if not r or not h:
        return ([("delete", r, [])] if r else []) + ([("insert", [], h)] if h else [])
    chunks = jiwer.process_words(ref, hyp).alignments[0]
    return [(c.type, r[c.ref_start_idx:c.ref_end_idx], h[c.hyp_start_idx:c.hyp_end_idx]) for c in chunks]


def count_errors(chunks):
    """(substitutions, deletions, insertions) from an alignment."""
    n = {"substitute": 0, "delete": 0, "insert": 0, "equal": 0}
    for typ, rw, hw in chunks:
        n[typ] += max(len(rw), len(hw))
    return n["substitute"], n["delete"], n["insert"]


def pra_block(sid, chunks):
    """One utterance in sclite .pra style: id, scores, aligned REF/HYP (errors in UPPERCASE), Eval."""
    R, H, E = [], [], []
    n_c = 0
    for typ, rw, hw in chunks:
        for i in range(max(len(rw), len(hw))):
            a = rw[i] if i < len(rw) else ""
            b = hw[i] if i < len(hw) else ""
            if typ == "equal":
                e = ""
                n_c += 1
            elif typ == "substitute":
                a, b, e = a.upper(), b.upper(), "S"
            elif typ == "delete":
                a, b, e = a.upper(), "*" * len(a), "D"
            else:
                a, b, e = "*" * len(b), b.upper(), "I"
            w = max(len(a), len(b), 1)
            R.append(a.ljust(w)); H.append(b.ljust(w)); E.append(e.ljust(w))
    s, d, i = count_errors(chunks)
    return (f"id: ({sid})\n"
            f"Scores: (#C #S #D #I) {n_c} {s} {d} {i}\n"
            f"REF:  {' '.join(R)}\n"
            f"HYP:  {' '.join(H)}\n"
            f"Eval: {' '.join(E)}\n\n")


# ---- 2. Warm-up (first GPU calls are slow and would inflate RTF) ----
warm, _ = sf.read(CLEAN_DIR / f"{pd.read_csv(CLEAN_MANIFEST).segment_id[0]}.wav", dtype="float32")
for _ in range(N_WARMUP):
    transcribe(warm)
if CUDA:
    torch.cuda.reset_peak_memory_stats()

# ---- 3. Decode every condition and score ----
OUT_DIR.mkdir(parents=True, exist_ok=True)
summary = []
for cond in conds:
    manifest, audio_dir = load_condition(cond)
    if args.limit:                                    # first N per source, so both sources appear
        manifest = manifest.groupby("source").head(args.limit)

    rows, pra = [], []
    for r in manifest.to_dict("records"):
        assert not is_garbage(r["text"]), r["segment_id"]
        audio, sr = sf.read(audio_dir / f"{r['segment_id']}.wav", dtype="float32")
        assert sr == SR, f"{r['segment_id']}: {sr} Hz"
        hyp, conf, elapsed = transcribe(audio)

        ref_n, hyp_n = normalize_ref(r["text"]), normalize_hyp(hyp)
        chunks = align(ref_n, hyp_n)
        sub, dele, ins = count_errors(chunks)
        pra.append(pra_block(r["segment_id"], chunks))
        rows.append({"segment_id": r["segment_id"], "aid": r["aid"], "source": r["source"],
                     "duration": len(audio) / SR, "ref": r["text"], "hyp": hyp,
                     "ref_norm": ref_n, "hyp_norm": hyp_n, "n_ref": len(ref_n.split()),
                     "sub": sub, "del": dele, "ins": ins,
                     "conf": conf, "compute_s": elapsed})

    def wer(d):
        return 100 * (d["sub"].sum() + d["del"].sum() + d["ins"].sum()) / d["n_ref"].sum()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"{cond}.csv", index=False)
    with open(OUT_DIR / f"{cond}.pra", "w") as f:
        f.write(f"Condition: {cond}   WER: {wer(df):.2f}%   ({len(df)} utterances)\n\n")
        f.writelines(pra)

    n = df["n_ref"].sum()
    summary.append({"condition": cond, "n_utts": len(df),
                    "wer": wer(df),
                    "wer_podcast": wer(df[df.source == "podcast"]),
                    "wer_youtube": wer(df[df.source == "youtube"]),
                    "sub": 100 * df["sub"].sum() / n, "del": 100 * df["del"].sum() / n,
                    "ins": 100 * df["ins"].sum() / n,
                    "rtf": df["compute_s"].sum() / df["duration"].sum()})
    print(f"{cond:12s} WER {summary[-1]['wer']:5.2f}%  ({len(df)} utts)")

# ---- 4. Save summary table ----
summ = pd.DataFrame(summary).round(4)
summ["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if CUDA else float("nan")
summ["device"] = str(model.device)
summ.to_csv(OUT_DIR / "summary.csv", index=False)
print(summ.to_string(index=False))