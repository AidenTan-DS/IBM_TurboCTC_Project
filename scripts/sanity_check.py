"""
sanity_check.py — Does beam search with beam = 1 and no LM give the same text as greedy?

It should. For every sentence where it does not, this script says which part is responsible:
    beam_search    pyctcdecode's output differs from a plain beam = 1 decode of the same labels
    label_cleanup  removing punctuation / case from the tokens before decoding changed the text
    both           both of the above
    tie            two tokens had exactly the same score in some frame, so either choice is valid

Needs only the clean test audio (no MUSAN, no language model). Works on CUDA, Apple GPU or CPU.

Usage (from the project root):
    .venv/bin/python scripts/sanity_check.py --limit 10    # quick test: 10 sentences per source
    .venv/bin/python scripts/sanity_check.py               # all 500 sentences

Output: outputs/sanity_check_fixed_clean.csv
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
args = ap.parse_args()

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


# ---- 4. Run ----
base = pd.read_csv(ROOT / "results/baseline/clean.csv", keep_default_na=False)
if args.limit:
    base = base.groupby("source").head(args.limit)

rows = []
for n, r in enumerate(base.itertuples(), 1):
    lp = log_probs(ROOT / f"data/giga_test_subset/{r.segment_id}.wav")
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
    rows.append({"segment_id": r.segment_id, "source": r.source, "cause": cause, "has_tie": tie, "ref": r.ref_norm,
                 "greedy": g, "plain_beam1": p, "beam1": b, "team_greedy": r.hyp_norm})
    if n % 50 == 0 or n == len(base):
        print(f"{n}/{len(base)}", flush=True)

# ---- 5. Report ----
res = pd.DataFrame(rows)
out = ROOT / "outputs"
out.mkdir(exist_ok=True)
res.to_csv(out / "sanity_check_fixed_clean.csv", index=False)

bad = res[res.cause != ""]
print("\n===== RESULT =====")
print(f"sentences: {len(res)} | beam1 == greedy: {len(res) - len(bad)} | different: {len(bad)}")
print("cause of the differences:", bad.cause.value_counts().to_dict())
for s in ["team_greedy", "greedy", "plain_beam1", "beam1"]:
    print(f"WER {s:12s} {100 * jiwer.wer(list(res.ref), list(res[s])):.2f}%")
print(f"same text as the team's GPU run: {(res.greedy == res.team_greedy).sum()} of {len(res)}")
for r in bad.head(15).itertuples():
    print(f"\n[{r.cause}] {r.segment_id}\n  greedy: {r.greedy}\n  beam1 : {r.beam1}")
print("\nsaved: outputs/sanity_check_fixed_clean.csv")
