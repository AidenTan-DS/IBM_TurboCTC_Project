"""
cache_logprobs.py — run the model once and save per-frame top-k log-probs for every condition.

Why: LM decoding experiments (beam size, alpha / beta / unk_score_offset tuning, OOV analysis,
confidence gating, N-best export) only need the model's output, not the audio. With this cache
they run on any CPU (e.g. a laptop) and are exactly repeatable. Read it with src/logprob_cache.py.

Input:
    --set test:  configs/giga_test_subset.csv + data/giga_test_subset/ (clean),
                 data/noisy/<cond>/ (from make_noisy.py)
    --set dev:   configs/giga_dev_subset.csv + data/giga_dev/ (clean),
                 data/noisy_dev/<cond>/ (from make_noisy.py --set dev)
    --ckpt:      optional fine-tuned weights / LoRA adapters (best.pt from finetune.py)

Output: data/cache/<name>/<set>/  (git-ignored; see src/logprob_cache.py for the format)
    <cond>.npz, <cond>.csv, vocab.json, info.json (model revision, k, checkpoint, date)
    The csv includes the greedy text (repeats kept: group_tokens=False) and mean confidence
    (mean max probability over non-blank frames, same definition as run_baseline.py).

Usage (from the project root, GPU recommended; ~1 min per test condition on an RTX 3060 Ti):
    .venv/bin/python scripts/cache_logprobs.py --set dev                     # all 16 conditions
    .venv/bin/python scripts/cache_logprobs.py --set test
    .venv/bin/python scripts/cache_logprobs.py --set test --conds clean babble_5dB --limit 5   # quick test
    .venv/bin/python scripts/cache_logprobs.py --set dev --ckpt data/finetune/lora16_xs/best.pt --name lora16_xs
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from transformers import AutoModelForCTC, AutoProcessor

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.logprob_cache import BLANK_ID

KINDS = ["noise", "music", "babble", "babble_en", "white"]
SNRS = [10, 5, 0]
ALL_CONDS = ["clean"] + [f"{k}_{s}dB" for k in KINDS for s in SNRS]
SETS = {  # name: (clean manifest, clean audio dir, noisy root)
    "test": (Path("configs/giga_test_subset.csv"), Path("data/giga_test_subset"), Path("data/noisy")),
    "dev": (Path("configs/giga_dev_subset.csv"), Path("data/giga_dev"), Path("data/noisy_dev")),
}

ap = argparse.ArgumentParser()
ap.add_argument("--set", choices=list(SETS), default="dev")
ap.add_argument("--conds", nargs="+", default=ALL_CONDS)
ap.add_argument("--topk", type=int, default=128)
ap.add_argument("--name", default="base", help="cache name, e.g. base or the LoRA run name")
ap.add_argument("--ckpt", default=None, help="fine-tuned weights / LoRA adapters from finetune.py")
ap.add_argument("--limit", type=int, default=None, help="only the first N utterances (quick test)")
ap.add_argument("--precision", choices=["auto", "bf16", "fp32"], default="auto",
                help="auto: bf16 (the model's own dtype) on GPUs that support it, fp32 on older GPUs "
                     "(T4, P100) and CPU. Only compare caches made with the same precision "
                     "(info.json records it; wer_from_cache.py --vs warns otherwise).")
args = ap.parse_args()
if args.precision == "auto":
    gpu_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    args.precision = "bf16" if gpu_bf16 else "fp32"

manifest, clean_dir, noisy_root = SETS[args.set]
out_dir = Path("data/cache") / args.name / args.set
out_dir.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load(open("configs/model.yaml"))
processor = AutoProcessor.from_pretrained(cfg["model_id"], revision=cfg["revision"])
model = AutoModelForCTC.from_pretrained(cfg["model_id"], revision=cfg["revision"], device_map="auto",
                                        dtype=torch.bfloat16 if args.precision == "bf16" else torch.float32).eval()
if args.ckpt:
    sys.path.append(str(Path(__file__).resolve().parent))
    from finetune import load_finetuned
    load_finetuned(model, args.ckpt).eval()
tok = processor.tokenizer
SR = processor.feature_extractor.sampling_rate

json.dump(tok.convert_ids_to_tokens(list(range(len(tok)))), open(out_dir / "vocab.json", "w"))
json.dump({"model_id": cfg["model_id"], "revision": cfg["revision"], "topk": args.topk, "ckpt": args.ckpt,
           "set": args.set, "date": datetime.date.today().isoformat(),
           "device": str(model.device), "dtype": str(model.dtype)},
          open(out_dir / "info.json", "w"), indent=2)

clean_df = pd.read_csv(manifest)
if args.limit:
    clean_df = clean_df.head(args.limit)

for cond in args.conds:
    audio_dir = clean_dir if cond == "clean" else noisy_root / cond
    if not audio_dir.exists():
        print(f"{cond}: {audio_dir} missing, skipped (run make_noisy.py first)")
        continue
    t0 = time.time()
    all_ids, all_lp, offsets, rows = [], [], [0], []
    for r in clean_df.itertuples():
        audio, sr = sf.read(audio_dir / f"{r.segment_id}.wav", dtype="float32")
        assert sr == SR
        inputs = processor(audio, sampling_rate=SR, return_tensors="pt").to(model.device, dtype=model.dtype)
        with torch.no_grad():
            lp = model(**inputs).logits[0].float().log_softmax(-1)
        top_lp, top_ids = lp.topk(args.topk, dim=-1)                  # sorted, best first
        best = top_ids[:, 0].tolist()
        collapsed = [t for i, t in enumerate(best) if t != BLANK_ID and (i == 0 or t != best[i - 1])]
        nonblank = top_ids[:, 0] != BLANK_ID
        conf = top_lp[nonblank, 0].exp().mean().item() if nonblank.any() else float("nan")
        all_ids.append(top_ids.cpu().numpy().astype(np.int16))
        all_lp.append(top_lp.cpu().numpy().astype(np.float16))
        offsets.append(offsets[-1] + lp.shape[0])
        rows.append({"segment_id": r.segment_id, "aid": r.aid, "source": r.source, "duration": r.duration,
                     "ref": r.text, "n_frames": lp.shape[0],
                     "greedy": tok.decode(collapsed, skip_special_tokens=True, group_tokens=False),
                     "conf": conf})
    np.savez(out_dir / f"{cond}.npz", ids=np.concatenate(all_ids), logp=np.concatenate(all_lp),
             offsets=np.array(offsets, dtype=np.int64))
    pd.DataFrame(rows).to_csv(out_dir / f"{cond}.csv", index=False)
    mb = (out_dir / f"{cond}.npz").stat().st_size / 1e6
    print(f"{args.set}/{cond}: {len(rows)} utts, {offsets[-1]} frames, {mb:.0f} MB, {time.time() - t0:.0f} s",
          flush=True)
