"""
run_attempt_pruned3gram.py — greedy CTC vs an external LibriSpeech 3-gram.

Same evaluation audio and the same frozen TurboCTC forward as run_baseline.py.
Each clip is forwarded once. The greedy transcript is the baseline decode of those
logits. The LM transcript is CTC beam search with one pruned OpenSLR 3-gram
(https://www.openslr.org/11/). No acoustic retraining.

The two files never share a results folder:
    results/pruned3gram_1e-7/     3-gram.pruned.1e-7
    results/pruned3gram_3e-7/     3-gram.pruned.3e-7

Output (per LM folder):
    - <condition>.csv    one row per utterance: greedy text, winning beam text,
                         second-best beam text, acoustic score, and 3-gram score
    - <condition>.pra    sclite alignment of the LM hypothesis
    - summary.csv        wer_greedy, wer_lm, wer_delta, rtf, decode_rtf

wer_delta = wer_lm - wer_greedy (negative means the 3-gram helped).
rtf       = acoustic forward time / audio duration (same definition as the baseline).
decode_rtf = beam-search time / audio duration (the extra processing cost).
conf      = mean max softmax over frames whose greedy argmax is not blank.

Usage (from the project root):
    .venv\\Scripts\\python.exe scripts\\run_attempt_pruned3gram.py --limit 10 --lm both
    .venv\\Scripts\\python.exe scripts\\run_attempt_pruned3gram.py --conds clean babble_5dB --limit 10 --lm 1e-7

alpha, beta, and beam are starting values. Tune them on a dev set, never on this test subset.
"""
import argparse
import gzip
import sys
import time
from pathlib import Path

import jiwer
import pandas as pd
import requests
import soundfile as sf
import torch
import yaml
from pyctcdecode import build_ctcdecoder
from transformers import AutoModelForCTC, AutoProcessor

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.normalize import is_garbage, normalize_hyp, normalize_ref

# ---- Settings ----
CLEAN_MANIFEST = Path("configs/giga_test_subset.csv")
CLEAN_DIR = Path("data/giga_test_subset")
NOISY_DIR = Path("data/noisy")
LM_DIR = Path("data/lm")
BLANK_ID = 0
N_WARMUP = 5
OPENSLR = "https://www.openslr.org/resources/11"
LMS = {
    "1e-7": "3-gram.pruned.1e-7",
    "3e-7": "3-gram.pruned.3e-7",
}

ap = argparse.ArgumentParser()
ap.add_argument("--conds", nargs="+", default=None, help="default: clean + every folder in data/noisy")
ap.add_argument("--limit", type=int, default=None, help="only the first N utterances per source")
ap.add_argument("--lm", choices=["1e-7", "3e-7", "both"], default="both")
ap.add_argument("--alpha", type=float, default=0.5, help="LM weight (untuned default)")
ap.add_argument("--beta", type=float, default=1.0, help="word insertion bonus (untuned default)")
ap.add_argument("--beam", type=int, default=32)
args = ap.parse_args()
run_t0 = time.perf_counter()

conds = args.conds or ["clean"] + sorted(p.name for p in NOISY_DIR.iterdir() if p.is_dir())
tags = list(LMS) if args.lm == "both" else [args.lm]

try:
    import kenlm  # noqa: F401  OpenSLR ARPA files are read by the kenlm bindings
except ImportError as exc:
    raise SystemExit(
        "kenlm is not installed, so the OpenSLR 3-gram files cannot be loaded. "
        "Install the Visual Studio C++ build tools, then from the project root run:\n"
        "uv pip install https://github.com/kpu/kenlm/archive/master.zip --python .venv\\Scripts\\python.exe"
    ) from exc


def ensure_lowercase_arpa(tag):
    """Download one OpenSLR 3-gram if needed and cache a lowercased .arpa copy."""
    LM_DIR.mkdir(parents=True, exist_ok=True)
    stem = LMS[tag]
    gz_path = LM_DIR / f"{stem}.arpa.gz"
    lower_path = LM_DIR / f"{stem}.lowercase.arpa"
    if lower_path.exists() and lower_path.stat().st_size > 0:
        return lower_path
    if not gz_path.exists():
        url = f"{OPENSLR}/{stem}.arpa.gz"
        print(f"downloading {url}")
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(gz_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
    print(f"lowercasing {gz_path.name}")
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as src, open(lower_path, "w", encoding="utf-8") as dst:
        for line in src:
            dst.write(line.lower())
    return lower_path


def ctc_labels(tokenizer):
    """Vocab in logit-index order. Index 0 is the CTC blank this project already drops."""
    labels = tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))
    labels[BLANK_ID] = ""
    return labels


def sync():
    """Wait for the GPU to finish, so timings are correct (no-op on CPU)."""
    if CUDA:
        torch.cuda.synchronize()


def load_condition(cond):
    """Return (manifest DataFrame, audio folder) for a condition name."""
    if cond == "clean":
        return pd.read_csv(CLEAN_MANIFEST), CLEAN_DIR
    return pd.read_csv(NOISY_DIR / cond / "manifest.csv"), NOISY_DIR / cond


def forward(audio):
    """One TurboCTC forward. Returns (logits[time, vocab], confidence, acoustic seconds)."""
    inputs = processor(audio, sampling_rate=SR, return_tensors="pt").to(model.device, dtype=model.dtype)
    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    sync()
    elapsed = time.perf_counter() - t0

    probs = logits.float().softmax(-1)
    best_p, ids = probs.max(-1)
    nonblank = ids != BLANK_ID
    conf = best_p[nonblank].mean().item() if nonblank.any() else float("nan")
    return logits, conf, elapsed


def greedy_text(logits):
    """Argmax, drop blank, collapse repeats. The baseline transcript."""
    ids = logits.argmax(-1).tolist()
    collapsed = [t for i, t in enumerate(ids) if t != BLANK_ID and (i == 0 or t != ids[i - 1])]
    return processor.tokenizer.decode(collapsed, skip_special_tokens=True)


def align(ref, hyp):
    """Word alignment of normalized ref vs hyp as [(type, ref_words, hyp_words)]."""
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


def wer_of(frame, prefix):
    """Corpus WER (%) for the greedy or LM error columns."""
    errors = frame[f"sub_{prefix}"].sum() + frame[f"del_{prefix}"].sum() + frame[f"ins_{prefix}"].sum()
    return 100 * errors / frame["n_ref"].sum()


# ---- 1. Load the frozen acoustic model (pinned revision) ----
cfg = yaml.safe_load(open("configs/model.yaml"))
processor = AutoProcessor.from_pretrained(cfg["model_id"], revision=cfg["revision"])
model = AutoModelForCTC.from_pretrained(cfg["model_id"], revision=cfg["revision"], device_map="auto").eval()
SR = processor.feature_extractor.sampling_rate
CUDA = torch.cuda.is_available()
labels = ctc_labels(processor.tokenizer)

# ---- 2. Warm up the acoustic forward only (beam search is the measured extra cost) ----
warm, _ = sf.read(CLEAN_DIR / f"{pd.read_csv(CLEAN_MANIFEST).segment_id[0]}.wav", dtype="float32")
for _ in range(N_WARMUP):
    forward(warm)
if CUDA:
    torch.cuda.reset_peak_memory_stats()

# ---- 3. One pass per 3-gram. Each pass names the file it is using. ----
for tag in tags:
    lm_name = LMS[tag]
    print(f"LM: {lm_name}")
    arpa = ensure_lowercase_arpa(tag)
    decoder = build_ctcdecoder(labels, kenlm_model_path=str(arpa), alpha=args.alpha, beta=args.beta)
    out_dir = Path(f"results/pruned3gram_{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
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
            logits, conf, compute_s = forward(audio)
            hyp_greedy = greedy_text(logits)

            t0 = time.perf_counter()
            beams = decoder.decode_beams(logits.float().cpu().numpy(), beam_width=args.beam)
            decode_s = time.perf_counter() - t0
            hyp_lm, _, _, logit_score, combined = beams[0]
            hyp_second = beams[1][0] if len(beams) > 1 else ""
            # combined = acoustic logit score + scaled 3-gram score
            lm_score = float(combined) - float(logit_score)

            ref_n = normalize_ref(r["text"])
            greedy_n, lm_n = normalize_hyp(hyp_greedy), normalize_hyp(hyp_lm)
            greedy_chunks, lm_chunks = align(ref_n, greedy_n), align(ref_n, lm_n)
            sub_g, del_g, ins_g = count_errors(greedy_chunks)
            sub_l, del_l, ins_l = count_errors(lm_chunks)
            pra.append(pra_block(r["segment_id"], lm_chunks))
            rows.append({
                "segment_id": r["segment_id"], "aid": r["aid"], "source": r["source"],
                "lm": tag, "duration": len(audio) / SR, "ref": r["text"],
                "hyp_greedy": hyp_greedy, "hyp_lm": hyp_lm, "hyp_second": hyp_second,
                "beam": args.beam, "beam_logit_score": float(logit_score), "beam_lm_score": lm_score,
                "ref_norm": ref_n, "hyp_greedy_norm": greedy_n, "hyp_lm_norm": lm_n,
                "n_ref": len(ref_n.split()),
                "sub_greedy": sub_g, "del_greedy": del_g, "ins_greedy": ins_g,
                "sub_lm": sub_l, "del_lm": del_l, "ins_lm": ins_l,
                "conf": conf, "compute_s": compute_s, "decode_s": decode_s,
            })

        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"{cond}.csv", index=False)
        wer_g, wer_l = wer_of(df, "greedy"), wer_of(df, "lm")
        with open(out_dir / f"{cond}.pra", "w") as f:
            f.write(f"LM: {lm_name}   Condition: {cond}   "
                    f"WER greedy: {wer_g:.2f}%   WER lm: {wer_l:.2f}%   ({len(df)} utterances)\n\n")
            f.writelines(pra)

        n = df["n_ref"].sum()
        summary.append({
            "lm": tag, "condition": cond, "n_utts": len(df),
            "wer_greedy": wer_g, "wer_lm": wer_l, "wer_delta": wer_l - wer_g,
            "wer_greedy_podcast": wer_of(df[df.source == "podcast"], "greedy"),
            "wer_lm_podcast": wer_of(df[df.source == "podcast"], "lm"),
            "wer_greedy_youtube": wer_of(df[df.source == "youtube"], "greedy"),
            "wer_lm_youtube": wer_of(df[df.source == "youtube"], "lm"),
            "sub_lm": 100 * df["sub_lm"].sum() / n,
            "del_lm": 100 * df["del_lm"].sum() / n,
            "ins_lm": 100 * df["ins_lm"].sum() / n,
            "rtf": df["compute_s"].sum() / df["duration"].sum(),
            "decode_rtf": df["decode_s"].sum() / df["duration"].sum(),
            "alpha": args.alpha, "beta": args.beta, "beam": args.beam,
        })
        print(f"{cond:12s} LM {tag:5s}  greedy {wer_g:5.2f}%  lm {wer_l:5.2f}%  "
              f"delta {wer_l - wer_g:+5.2f}  ({len(df)} utts)")

    summ = pd.DataFrame(summary).round(4)
    summ["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if CUDA else float("nan")
    summ["device"] = str(model.device)
    summ.to_csv(out_dir / "summary.csv", index=False)
    print(summ.to_string(index=False))
    print()

elapsed = time.perf_counter() - run_t0
minutes, seconds = divmod(elapsed, 60)
print(f"Elapsed: {int(minutes)} min {seconds:.2f} sec")
