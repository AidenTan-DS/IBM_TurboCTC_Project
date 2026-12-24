"""
sanity_check.py — Does beam search with beam = 1 and no LM give the same text as greedy?

It should. For every sentence where it does not, this script says which part is responsible:
    beam_search    pyctcdecode's output differs from a plain beam = 1 decode of the same labels
    label_cleanup  removing punctuation / case from the tokens before decoding changed the text
    both           both of the above
    tie            two tokens had exactly the same score in some frame, so either choice is valid

No language model needed. Works on CUDA, Apple GPU or CPU.
Clean audio: data/giga_test_subset/. Noisy audio: data/noisy/<condition>/ (made by make_noisy.py).

Usage (from the project root):
    .venv/bin/python scripts/sanity_check.py --limit 10                       # quick test, clean
    .venv/bin/python scripts/sanity_check.py                                  # all 500, clean
    .venv/bin/python scripts/sanity_check.py --conds noise_5dB music_5dB      # other conditions
    .venv/bin/python scripts/sanity_check.py --conds all5dB                   # clean + the 5 noise conditions at 5 dB

Output: outputs/sanity_check_fixed_<condition>.csv for each condition, and outputs/sanity_check_summary.csv
"""
import argparse
import sys
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from pyctcdecode import build_ctcdecoder
from transformers import AutoModelForCTC, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.beam import LabelMap, patch_pyctcdecode
from src.normalize import normalize_hyp

BLANK = 0
ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="only the first N sentences per source")
ap.add_argument("--conds", nargs="+", default=["clean"], help="conditions, or all5dB")
args = ap.parse_args()
ALL5 = ["clean", "noise_5dB", "music_5dB", "white_5dB", "babble_en_5dB", "babble_5dB"]
CONDS = ALL5 if args.conds == ["all5dB"] else args.conds

# ---- 1. Model ----
cfg = yaml.safe_load(open(ROOT / "configs/model.yaml"))
processor = AutoProcessor.from_pretrained(cfg["model_id"], revision=cfg["revision"])
model = AutoModelForCTC.from_pretrained(cfg["model_id"], revision=cfg["revision"], device_map="auto").eval()
tok = processor.tokenizer
VOCAB = tok.convert_ids_to_tokens(list(range(len(tok))))
print("device:", model.device)


# ---- 2. Labels and decoder, with the fixes in src/beam.py ----
patch_pyctcdecode()
labels = LabelMap(VOCAB)
decoder = build_ctcdecoder(labels.labels)
print(f"labels: {len(labels.labels)} | labels with a break inside: {len(labels.odd)} {labels.odd[:10]}")


# ---- 3. Three decodes of the same model output ----
def collapse(ids):
    """CTC rule: merge repeats, then drop blanks."""
    return [int(i) for k, i in enumerate(ids) if i != BLANK and (k == 0 or i != ids[k - 1])]


def greedy(lp):
    """Greedy on the original tokens."""
    return tok.decode(collapse(lp.argmax(-1)), group_tokens=False).replace("-", " ")


def log_probs(path):
    audio, sr = sf.read(path, dtype="float32")
    x = processor(audio, sampling_rate=sr, return_tensors="pt").to(model.device, dtype=model.dtype)
    with torch.no_grad():
        return model(**x).logits[0].float().log_softmax(-1).cpu().numpy()


# ---- 4. Run one condition ----
def run(cond):
    base = pd.read_csv(ROOT / f"results/baseline/{cond}.csv", keep_default_na=False)
    if args.limit:
        base = base.groupby("source").head(args.limit)
    audio_dir = ROOT / ("data/giga_test_subset" if cond == "clean" else f"data/noisy/{cond}")
    rows = []
    for n, r in enumerate(base.itertuples(), 1):
        lp = log_probs(audio_dir / f"{r.segment_id}.wav")
        m = labels.merge(lp)
        top2 = np.sort(lp, axis=-1)[:, -2:]
        tie = bool((top2[:, 0] == top2[:, 1]).any())          # two tokens with exactly the same score
        g = normalize_hyp(greedy(lp))
        p = normalize_hyp(labels.greedy(m))
        b = normalize_hyp(decoder.decode(m, beam_width=1))
        cause = {(False, False): "", (True, False): "beam_search",
                 (False, True): "label_cleanup", (True, True): "both"}[(b != p, p != g)]
        if b == g:
            cause = ""
        elif tie:
            cause = "tie"
        rows.append({"cond": cond, "segment_id": r.segment_id, "source": r.source, "cause": cause, "has_tie": tie,
                     "ref": r.ref_norm, "greedy": g, "plain_beam1": p, "beam1": b, "team_greedy": r.hyp_norm})
        if n % 50 == 0 or n == len(base):
            print(f"  {cond}: {n}/{len(base)}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"sanity_check_fixed_{cond}.csv", index=False)

    bad = res[res.cause != ""]
    wer = {s: round(100 * jiwer.wer(list(res.ref), list(res[s])), 2) for s in ["team_greedy", "greedy", "beam1"]}
    print(f"\n===== {cond} =====")
    print(f"sentences: {len(res)} | beam1 == greedy: {len(res) - len(bad)} | different: {len(bad)}")
    print("cause of the differences:", bad.cause.value_counts().to_dict())
    print("WER team_greedy / greedy / beam1:", wer)
    print(f"same text as the team's GPU run: {(res.greedy == res.team_greedy).sum()} of {len(res)}")
    for r in bad[bad.cause != "tie"].head(5).itertuples():
        print(f"  [{r.cause}] {r.segment_id}\n    greedy: {r.greedy}\n    beam1 : {r.beam1}")
    return {"cond": cond, "sentences": len(res), "different": len(bad),
            **{c: int((bad.cause == c).sum()) for c in ["tie", "beam_search", "label_cleanup", "both"]},
            **{f"wer_{k}": v for k, v in wer.items()},
            "same_as_team": int((res.greedy == res.team_greedy).sum())}


OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
missing = [c for c in CONDS if c != "clean" and not (ROOT / f"data/noisy/{c}").is_dir()]
if missing:
    sys.exit(f"missing audio folders: {missing}. Create them with scripts/make_noisy.py first.")
summary = pd.DataFrame([run(c) for c in CONDS])
summary.to_csv(OUT / "sanity_check_summary.csv", index=False)
print("\n===== SUMMARY =====")
print(summary.to_string(index=False))
print("\nsaved: outputs/sanity_check_fixed_<condition>.csv and outputs/sanity_check_summary.csv")
