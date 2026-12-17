"""
logprob_cache.py — read the per-frame log-probabilities saved by scripts/cache_logprobs.py.

The cache keeps, for every frame, only the top-k tokens (ids + log-probs, k=128 by default),
so LM decoding experiments can run on a laptop CPU without the model, audio or a GPU.
This file needs only numpy (no torch), so it also works in the light Mac environment.

Layout of one cache folder (e.g. data/cache/base/test/):
    <condition>.npz    ids     [total_frames, k] int16    token ids, sorted by log-prob (best first)
                       logp    [total_frames, k] float16  log-probs of those tokens
                       offsets [n_utts + 1]      int64    frames of utterance i = offsets[i]:offsets[i+1]
    <condition>.csv    one row per utterance, in the same order: segment_id, aid, source, duration,
                       ref (original transcript), n_frames, greedy (greedy text), conf
    vocab.json         the 16,384 token strings (index = token id; id 0 = CTC blank)

Usage:
    from src.logprob_cache import load_condition, dense
    meta, utts = load_condition("data/cache/base/test", "babble_5dB")
    ids, logp = utts[0]                 # top-k of the first utterance
    full = dense(ids, logp)             # [frames, 16384] float32 log-probs (for pyctcdecode etc.)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

VOCAB_SIZE = 16384
BLANK_ID = 0


def load_condition(folder, cond):
    """(metadata DataFrame, list of (ids, logp) per utterance) for one condition."""
    folder = Path(folder)
    z = np.load(folder / f"{cond}.npz")
    ids, logp, off = z["ids"], z["logp"], z["offsets"]
    meta = pd.read_csv(folder / f"{cond}.csv", keep_default_na=False)
    assert len(meta) == len(off) - 1, "csv and npz do not match"
    return meta, [(ids[off[i]:off[i + 1]], logp[off[i]:off[i + 1]]) for i in range(len(meta))]


def load_vocab(folder):
    """Token strings, index = token id."""
    return json.load(open(Path(folder) / "vocab.json"))


def dense(ids, logp, vocab_size=VOCAB_SIZE):
    """Top-k -> full [frames, vocab] log-prob matrix.

    The probability mass outside the top k is spread evenly over the remaining tokens, so each
    row still sums to 1. With k=128 that mass is tiny (usually < 1e-4), so decoding results are
    practically the same as with the full matrix.
    """
    ids = ids.astype(np.int64)
    lp = logp.astype(np.float32)
    rest = np.clip(1.0 - np.exp(lp).sum(1), 1e-12, None)          # mass outside the top k
    fill = np.log(rest / (vocab_size - ids.shape[1]))
    out = np.repeat(fill[:, None], vocab_size, axis=1)
    np.put_along_axis(out, ids, lp, axis=1)
    return out


def greedy_ids(ids):
    """Greedy CTC token ids from a cached utterance: argmax, collapse repeats, drop blanks.
    Decode the result with tokenizer.decode(..., skip_special_tokens=True, group_tokens=False)."""
    best = ids[:, 0].astype(int).tolist()                         # column 0 = best token
    return [t for i, t in enumerate(best) if t != BLANK_ID and (i == 0 or t != best[i - 1])]
