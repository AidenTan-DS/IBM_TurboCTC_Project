"""
beam.py — Make the model's output safe to use with pyctcdecode 0.5.0.

Fixes two problems found by scripts/sanity_check.py:
  1. Word-break bug in pyctcdecode. A lone '▁' candidate, even a losing one, could split a word in
     another beam ("won't" -> "won t"). patch_pyctcdecode() removes that shared flag.
  2. Token cleanup. Punctuation was deleted, so "amazon.com" -> "amazoncom" and "$35" -> "35".
     Now punctuation is a word break and $ % etc. are kept, as in the text normalizer used for WER.
     Between two digits, "," is dropped (9,000 -> 9000) and "." is kept (4.55).

Usage:
    from src.beam import LabelMap, patch_pyctcdecode
    patch_pyctcdecode()                     # once, before decoding
    lm = LabelMap(VOCAB)                    # VOCAB = token strings, id 0 = CTC blank
    decoder = build_ctcdecoder(lm.labels)
    text = decoder.decode(lm.merge(log_probs), beam_width=32)
"""
import inspect
import re

import numpy as np

BLANK = 0
KEEP = "$%€£¢"


def patch_pyctcdecode():
    """A lone '▁' already ends the current word, so it must not also force a break in the next beam."""
    import pyctcdecode.decoder as D
    cls = D.BeamSearchDecoderCTC
    if getattr(cls, "_lone_break_patched", False):
        return
    src = inspect.getsource(cls._decode_logits)
    old = "if char[-1:] == BPE_TOKEN:"
    if src.count(old) != 1:
        raise RuntimeError("unexpected pyctcdecode version; this patch is for 0.5.0")
    src = src.replace(old, "if len(char) > 1 and char[-1:] == BPE_TOKEN:")
    ns = {}
    exec(inspect.cleandoc("\n" + src), D.__dict__, ns)
    cls._decode_logits = ns["_decode_logits"]
    cls._lone_break_patched = True


def _label(i, t):
    if i == BLANK or re.fullmatch(r"<.*>", t):          # blank, special tokens, byte tokens
        return ""
    t = re.sub(rf"[^\w▁'{KEEP}]", "▁", t.lower().replace("’", "'"))   # punctuation = word break
    return re.sub(r"▁+", "▁", t)


class LabelMap:
    def __init__(self, vocab):
        self.vocab = vocab
        tok_label = [_label(i, t) for i, t in enumerate(vocab)]
        self.labels = [""] + sorted((set(tok_label) | {"▁", "."}) - {""})
        pos = {l: k for k, l in enumerate(self.labels)}
        self.col = np.array([pos[l] for l in tok_label])
        self.brk, self.dot = pos["▁"], pos["."]
        self.comma_ids = [i for i, t in enumerate(vocab) if t == ","]
        self.dot_ids = [i for i, t in enumerate(vocab) if t == "."]
        self.odd = [l for l in self.labels if len(l) > 1 and "▁" in l[1:]]   # breaks inside a token

    def _between_digits(self, ids):
        """Frames whose best token is ',' or '.' directly between two digits."""
        special = set(self.comma_ids) | set(self.dot_ids)
        runs = [(t, i) for t, i in enumerate(ids) if i != BLANK]
        out = []
        for t, i in runs:
            if i in special:
                before = [j for s, j in runs if s < t and j != i]
                after = [j for s, j in runs if s > t and j != i]
                if before and after and self.vocab[before[-1]][-1:].isdigit() and self.vocab[after[0]][:1].isdigit():
                    out.append((t, i))
        return out

    def merge(self, lp):
        """[frames, tokens] log-probs -> [frames, labels]; max over tokens that share a label."""
        out = np.full((lp.shape[0], len(self.labels)), -1e4, dtype=np.float32)
        np.maximum.at(out.T, self.col, lp.T)
        for t, i in self._between_digits(lp.argmax(-1)):
            row = lp[t].copy()
            row[i] = -1e4
            out[t, self.brk] = row[self.col == self.brk].max(initial=-1e4)
            target = self.dot if i in self.dot_ids else BLANK
            out[t, target] = max(out[t, target], lp[t, i])
        return out

    def greedy(self, m):
        """Best label per frame. beam = 1 without an LM must give exactly this."""
        ids = m.argmax(-1)
        keep = [i for k, i in enumerate(ids) if i != BLANK and (k == 0 or i != ids[k - 1])]
        return " ".join("".join(self.labels[i] for i in keep).replace("▁", " ").split())
