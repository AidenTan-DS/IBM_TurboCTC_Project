"""
make_noisy.py — Create noisy versions of the fixed test subset.

Input:
    - configs/giga_test_subset.csv    manifest from make_subset.py
    - data/giga_test_subset/*.wav     original audio (must be 16 kHz mono)
    - data/musan/                     noise sources (see src/noise.py)

Output (one folder per condition, e.g. data/noisy/babble_5dB/):
    - <segment_id>.wav                16 kHz mono, 32-bit float (avoids clipping)
    - manifest.csv                    subset manifest + kind, noise_files, noise_offsets, snr_db

Usage (from the project root):
    .venv/bin/python scripts/make_noisy.py                           # noise/music/babble at 10 and 5 dB
    .venv/bin/python scripts/make_noisy.py --kinds babble --snrs 0   # one extra condition
    .venv/bin/python scripts/make_noisy.py --limit 20                # quick test on 20 utterances
Deterministic: re-running produces identical files.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.noise import SR, get_noise, mix

# ---- Settings ----
SUBSET = Path("configs/giga_test_subset.csv")
CLEAN_DIR = Path("data/giga_test_subset")
OUT_DIR = Path("data/noisy")

ap = argparse.ArgumentParser()
ap.add_argument("--kinds", nargs="+", default=["noise", "music", "babble"])
ap.add_argument("--snrs", nargs="+", type=float, default=[10, 5])
ap.add_argument("--limit", type=int, default=None, help="only the first N utterances")
args = ap.parse_args()

subset = pd.read_csv(SUBSET)
if args.limit:
    subset = subset.head(args.limit)

for kind in args.kinds:
    # ---- 1. Load speech and pick the noise for each utterance once (reused at every SNR) ----
    rows, signals = [], {}
    for r in subset.to_dict("records"):
        sid = r["segment_id"]
        speech, sr = sf.read(CLEAN_DIR / f"{sid}.wav", dtype="float32")
        if sr != SR or speech.ndim != 1:
            raise ValueError(f"{sid}: {sr} Hz, shape {speech.shape} (expected {SR} Hz mono)")
        noise, info = get_noise(kind, len(speech), sid)
        signals[sid] = (speech, noise)
        rows.append({**r, "kind": kind, **info})

    # ---- 2. Mix at each SNR and save audio + manifest ----
    for snr in args.snrs:
        cond = OUT_DIR / f"{kind}_{snr:g}dB"
        cond.mkdir(parents=True, exist_ok=True)
        for sid, (speech, noise) in signals.items():
            sf.write(cond / f"{sid}.wav", mix(speech, noise, snr), SR, subtype="FLOAT")
        pd.DataFrame(rows).assign(snr_db=snr).to_csv(cond / "manifest.csv", index=False)
        print(f"{cond}: {len(rows)} files")