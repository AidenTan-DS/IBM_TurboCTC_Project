"""
finetune.py — RQ3: fine-tune Granite TurboCTC on noisy GigaSpeech (LoRA or top layers).

What it does:
    - Two methods:
        --lora-r R   LoRA of rank R on every linear layer of all 16 conformer layers; the
                     original weights stay frozen (pilot: r=16, lr 5e-4 worked best)
        --n-layers N full training of the top N conformer layers, the rest frozen (bf16)
      --train-mid also trains the mid-layer self-conditioning CTC head (encoder.out / out_mid).
    - Trains with the model's own CTC loss on GigaSpeech XS (~10 h), with noise mixed in
      on the fly from the TRAIN pool of MUSAN (split="train"; dev and test noise files are never used):
          default 25% clean | 50% babble | 25% noise / music / white (--p-clean, --p-babble),
          or any mixture with --mix, e.g. --mix clean=0.2,music=0.8 or --mix clean=1 (control);
          SNR uniform in [--snr-min, --snr-max] dB (default 0-15).
      A new noise crop is drawn for every utterance in every epoch.
    - Targets: GigaSpeech text converted to the model's style
      (lowercase, <COMMA> -> ",", sentence-initial capitals, "I").
    - Every --eval-every steps: greedy WER on the 200-utterance dev subset, clean and
      babble 5 dB (DEV noise pool, same as data/noisy_dev/babble_5dB). Keeps the checkpoint
      with the fewest dev errors (clean + babble together). The test set is not touched here.
      Dev scores of the chosen step are slightly optimistic; re-check other conditions with
      cache_logprobs.py --set dev --ckpt ... and wer_from_cache.py.

Input:
    configs/model.yaml, configs/giga_xs.csv + data/giga_xs/ (or --train-csv configs/giga_s.csv),
    configs/giga_dev_subset.csv + data/giga_dev/, data/musan/  (from make_train_data.py)

Output (in --out, default data/finetune/<run name>/; git-ignored, checkpoints are large):
    best.pt     trainable weights of the best dev checkpoint (load with load_finetuned());
                with --lora-r, the LoRA A/B matrices + alpha (load_finetuned re-wraps the model)
    log.csv     step, train loss, dev WER clean / babble5, lr, seconds
    args.json   the settings of this run

Usage (from the project root, GPU):
    .venv/bin/python scripts/finetune.py --max-steps 20 --eval-every 10 --dev-limit 20   # quick test
    .venv/bin/python scripts/finetune.py                                                 # full run
    .venv/bin/python scripts/finetune.py --n-layers 8 --lr 3e-5 --name top8
    .venv/bin/python scripts/finetune.py --lora-r 16 --lr 5e-4 --batch-sec 90 --mix clean=0.2,babble=0.6,noise=0.0667,music=0.0667,white=0.0667 --snr-max 10 --eval-every 200 --name lora16_xs   # pilot LoRA
    .venv/bin/python scripts/finetune.py --lora-r 16 --lr 5e-4 --batch-sec 90 --mix clean=1 --name lora16_clean     # control: no noise
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCTC, AutoProcessor

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.noise import get_noise, mix
from src.normalize import normalize_hyp, normalize_ref

SR = 16000
BLANK_ID = 0
SEED = 42
PUNCT = {"<COMMA>": ",", "<PERIOD>": ".", "<QUESTIONMARK>": "?", "<EXCLAMATIONPOINT>": "!"}
OTHER_NOISE = ["noise", "music", "white"]


def parse_mix(text):
    """'clean=0.2,music=0.8' -> [("clean", 0.2), ("music", 0.8)]."""
    out = []
    for part in text.split(","):
        kind, w = part.split("=")
        assert kind in ("clean", "noise", "music", "babble", "babble_en", "white"), f"unknown kind {kind}"
        out.append((kind, float(w)))
    return out


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="top4")
    ap.add_argument("--train-csv", default="configs/giga_xs.csv", help="configs/giga_s.csv for GigaSpeech S")
    ap.add_argument("--out", default=None, help="default: data/finetune/<name>")
    ap.add_argument("--n-layers", type=int, default=4, help="number of top conformer layers to train")
    ap.add_argument("--train-mid", action="store_true", help="also train the mid-layer CTC head")
    ap.add_argument("--lora-r", type=int, default=0,
                    help="> 0: LoRA of this rank on every linear layer of all 16 layers (ignores --n-layers)")
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--p-clean", type=float, default=0.25, help="share of clean training utterances")
    ap.add_argument("--p-babble", type=float, default=0.5, help="share with babble (rest: noise/music/white)")
    ap.add_argument("--mix", type=parse_mix, default=None,
                    help="explicit training mixture, overrides --p-clean/--p-babble, e.g. "
                         "clean=0.2,music=0.8 | clean=1 | clean=0.2,babble_en=0.8 "
                         "(kinds: clean noise music babble babble_en white)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (for quick tests)")
    ap.add_argument("--batch-sec", type=float, default=120.0, help="max seconds of audio per batch")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--dev-limit", type=int, default=None, help="only the first N dev utterances")
    ap.add_argument("--snr-min", type=float, default=0.0)
    ap.add_argument("--snr-max", type=float, default=15.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--precision", choices=["auto", "bf16", "fp16"], default="auto",
                    help="auto: bf16 on GPUs that support it (RTX 30xx+, A100, L4), "
                         "fp16 on older ones (T4, P100: Colab / Kaggle free tier)")
    return ap.parse_args()


# ---------------------------------------------------------------- precision
# bf16: weights stored in bf16, autocast bf16 (the setting of all desktop runs so far).
# fp16: for GPUs without bf16 (T4, P100). Weights stay in fp32 (fp16 weights/activations can
#       overflow), autocast runs the matmuls in fp16, and a GradScaler multiplies the loss so that
#       small gradients do not underflow to 0 in fp16. Results should be close to bf16, not identical.
AMP_DTYPE = torch.bfloat16          # set by set_precision(); used by load_model, greedy and training


def bf16_supported():
    """True on GPUs with native bf16 (compute capability >= 8.0: RTX 30xx/40xx, A100, L4, H100)."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def set_precision(choice="auto"):
    """Pick bf16 or fp16 for this run ('auto' = bf16 if the GPU supports it); returns the dtype."""
    global AMP_DTYPE
    if choice == "auto":
        choice = "bf16" if bf16_supported() else "fp16"
    AMP_DTYPE = torch.bfloat16 if choice == "bf16" else torch.float16
    return AMP_DTYPE


def to_model_style(text: str) -> str:
    """GigaSpeech 'HELLO <COMMA> WORLD <PERIOD>' -> 'Hello, world.' (the model's output style)."""
    for tag, p in PUNCT.items():
        text = text.replace(" " + tag, p).replace(tag, p)
    text = re.sub(r"<[A-Z]+>", " ", text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"(^|[.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
    return re.sub(r"\bi\b", "I", text)


# ---------------------------------------------------------------- model helpers
def load_model(cfg, n_layers=None, train_mid=False, device="cuda"):
    """Load Granite (bf16 weights, or fp32 weights in fp16 mode; see set_precision);
    if n_layers is given, train only the top n conformer layers (kept in fp32).

    encoder.out / encoder.out_mid are the MID-layer self-conditioning CTC head (applied after
    layer num_layers/2), not the final output (that is ctc_head). They are trained only with train_mid.
    """
    weight_dtype = torch.bfloat16 if AMP_DTYPE == torch.bfloat16 else torch.float32
    model = AutoModelForCTC.from_pretrained(cfg["model_id"], revision=cfg["revision"],
                                            dtype=weight_dtype).to(device)
    if n_layers is not None:
        n_total = len(model.encoder.layers)
        top = list(range(n_total - n_layers, n_total))
        prefixes = [f"encoder.layers.{i}." for i in top]
        if train_mid:
            prefixes += ["encoder.out.", "encoder.out_mid."]
        for name, p in model.named_parameters():
            p.requires_grad = any(name.startswith(t) for t in prefixes)
        for i in top:                                   # trainable weights in fp32, frozen stay bf16
            model.encoder.layers[i].float()
        if train_mid:
            model.encoder.out.float()
            model.encoder.out_mid.float()
    return model


class LoRALinear(torch.nn.Module):
    """Frozen nn.Linear plus a trainable low-rank update: y = W x + (alpha / r) * B A x.

    B starts at zero, so at step 0 the model is exactly the original model.
    """

    def __init__(self, base: torch.nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.lora_A = torch.nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x):
        lora = (self.drop(x).to(self.lora_A.dtype) @ self.lora_A.T) @ self.lora_B.T
        return self.base(x) + (self.scale * lora).to(x.dtype)


def add_lora(model, r=16, alpha=32, dropout=0.05):
    """Freeze the whole model and wrap every nn.Linear inside all conformer layers with LoRALinear
    (attention q/k/v/o, both feed-forward modules, conv pointwise layers). Returns the wrapper names."""
    for p in model.parameters():
        p.requires_grad = False
    names = []
    for li, layer in enumerate(model.encoder.layers):
        for name, mod in list(layer.named_modules()):
            if isinstance(mod, torch.nn.Linear):
                parent = layer.get_submodule(name.rsplit(".", 1)[0]) if "." in name else layer
                setattr(parent, name.rsplit(".", 1)[-1], LoRALinear(mod, r, alpha, dropout))
                names.append(f"encoder.layers.{li}.{name}")
    return names


def lora_state(model, alpha):
    """LoRA A/B matrices of every wrapped layer, plus alpha (needed to rebuild the wrappers).
    Merging B A into the bf16 base weights is lossy (the update is below bf16 precision),
    so checkpoints keep the adapters and load_finetuned() re-wraps the model instead."""
    state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if "lora_" in n}
    state["__lora_alpha__"] = torch.tensor(float(alpha))
    return state


def set_train_mode(model, train: bool):
    """Dropout etc. only in the trainable layers; frozen layers always stay in eval mode."""
    model.eval()
    if train:
        for name, module in model.named_modules():
            if any(p.requires_grad for p in module.parameters(recurse=False)):
                module.train()


def trainable_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_finetuned(model, ckpt_path):
    """Overwrite the matching weights of `model` with a saved best.pt; returns the model.
    A LoRA checkpoint first wraps the model with LoRA layers of the saved rank and alpha."""
    state = torch.load(ckpt_path, map_location="cpu")
    if "__lora_alpha__" in state:
        alpha = float(state.pop("__lora_alpha__"))
        r = next(v for k, v in state.items() if k.endswith("lora_A")).shape[0]
        add_lora(model, r=r, alpha=alpha, dropout=0.0)
        model.eval()
    missing = set(state) - {n for n, _ in model.named_parameters()}
    assert not missing, f"unknown keys in checkpoint: {sorted(missing)[:3]}"
    model.load_state_dict(state, strict=False)
    return model


@torch.no_grad()
def greedy(model, processor, audio):
    """Greedy CTC transcription of one utterance (repeats collapsed once, blanks removed)."""
    inputs = processor(audio, sampling_rate=SR, return_tensors="pt").to(model.device)
    inputs["input_features"] = inputs["input_features"].to(model.dtype)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        ids = model(**inputs).logits[0].argmax(-1).tolist()
    keep = [t for i, t in enumerate(ids) if t != BLANK_ID and (i == 0 or t != ids[i - 1])]
    # group_tokens=False: we already collapsed repeats; the default would merge "on on" -> "on"
    return processor.tokenizer.decode(keep, skip_special_tokens=True, group_tokens=False)


# ---------------------------------------------------------------- data
class NoisyTrainSet(Dataset):
    """GigaSpeech XS utterances with a fresh random noise condition per epoch."""

    def __init__(self, df, args):
        self.df = df.reset_index(drop=True)
        self.args = args
        self.epoch = 0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        audio_dir = r.audio_dir if "audio_dir" in r else "data/giga_xs"
        audio, sr = sf.read(f"{audio_dir}/{r.segment_id}.wav", dtype="float32")
        assert sr == SR
        rng = np.random.default_rng([SEED, self.epoch, i])
        u = rng.random()
        a = self.args
        if a.mix:                                       # explicit mixture, e.g. clean=0.2,music=0.8
            kinds, probs = zip(*a.mix)
            kind = kinds[int(np.searchsorted(np.cumsum(probs), u * sum(probs), side="right"))]
        elif u < a.p_clean:
            kind = "clean"
        else:
            kind = "babble" if u < a.p_clean + a.p_babble else OTHER_NOISE[int(rng.integers(3))]
        if kind != "clean":
            snr = rng.uniform(self.args.snr_min, self.args.snr_max)
            noise, _ = get_noise(kind, len(audio), f"{r.segment_id}|ep{self.epoch}", split="train")
            audio = mix(audio, noise, snr).astype(np.float32)
        peak = np.abs(audio).max()
        if peak > 1.0:                                  # avoid clipping-level inputs
            audio = audio / peak
        return audio, to_model_style(r.text)


def duration_batches(durations, max_sec, rng):
    """Group indices of similar duration into batches of <= max_sec audio; shuffled batch order."""
    order = np.argsort(durations)
    batches, cur, total = [], [], 0.0
    for i in order:
        if cur and total + durations[i] > max_sec:
            batches.append(cur)
            cur, total = [], 0.0
        cur.append(int(i))
        total += durations[i]
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def make_collate(processor):
    def collate(items):
        audios, texts = zip(*items)
        feats = processor.feature_extractor(list(audios), sampling_rate=SR, return_tensors="pt")
        ids = [processor.tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
        labels = torch.full((len(ids), max(map(len, ids))), -100, dtype=torch.long)
        for k, x in enumerate(ids):
            labels[k, :len(x)] = torch.tensor(x)
        return {"input_features": feats["input_features"], "attention_mask": feats["attention_mask"],
                "labels": labels}
    return collate


# ---------------------------------------------------------------- dev evaluation
def load_dev(limit=None):
    """Dev audio, clean and babble 5 dB from the DEV noise pool (never used in training).
    Identical to data/noisy_dev/babble_5dB/ made by make_noisy.py --set dev."""
    df = pd.read_csv("configs/giga_dev_subset.csv")
    if limit:
        df = df.head(limit)
    clean, noisy, refs = [], [], []
    for r in df.itertuples():
        a, _ = sf.read(f"data/giga_dev/{r.segment_id}.wav", dtype="float32")
        n, _ = get_noise("babble", len(a), r.segment_id, split="dev")
        clean.append(a)
        noisy.append(mix(a, n, 5).astype(np.float32))
        refs.append(normalize_ref(r.text))
    return {"clean": clean, "babble5": noisy}, refs


def dev_errors(model, processor, dev, refs):
    """{condition: (errors, words)} with greedy decoding."""
    model.eval()
    out = {}
    for cond, audios in dev.items():
        err = 0
        for a, ref in zip(audios, refs):
            hyp = normalize_hyp(greedy(model, processor, a))
            if not ref.split():
                err += len(hyp.split())
            elif not hyp.split():
                err += len(ref.split())
            else:
                o = jiwer.process_words(ref, hyp)
                err += o.substitutions + o.deletions + o.insertions
        out[cond] = (err, sum(len(r.split()) for r in refs))
    set_train_mode(model, True)
    return out


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    out_dir = Path(args.out or f"data/finetune/{args.name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out_dir / "args.json", "w"), indent=2)
    torch.manual_seed(SEED)
    random.seed(SEED)

    cfg = yaml.safe_load(open("configs/model.yaml"))
    processor = AutoProcessor.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    set_precision(args.precision)
    use_scaler = AMP_DTYPE == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)   # no-op in bf16 mode
    print(f"precision: {'fp16 (fp32 weights + GradScaler)' if use_scaler else 'bf16'} on "
          f"{torch.cuda.get_device_name()}", flush=True)
    if args.lora_r > 0:
        model = load_model(cfg)
        wrapped = add_lora(model, r=args.lora_r, alpha=args.lora_alpha)
        print(f"LoRA r={args.lora_r} alpha={args.lora_alpha} on {len(wrapped)} linear layers", flush=True)
    else:
        model = load_model(cfg, n_layers=args.n_layers, train_mid=args.train_mid)

    def save_best():
        # LoRA: save only the adapters (A, B, alpha); load_finetuned() rebuilds the wrappers
        state = lora_state(model, args.lora_alpha) if args.lora_r > 0 else trainable_state(model)
        torch.save(state, out_dir / "best.pt")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_train / 1e6:.1f} M of "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M", flush=True)

    train_df = pd.read_csv(args.train_csv)
    train_set = NoisyTrainSet(train_df, args)
    collate = make_collate(processor)
    dev, refs = load_dev(args.dev_limit)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(SEED)
    steps_per_epoch = len(duration_batches(train_df.duration.to_numpy(), args.batch_sec, rng))
    total = min(args.max_steps or 10 ** 9, steps_per_epoch * args.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.0, 1 - s / total))
    print(f"{steps_per_epoch} steps/epoch, {total} steps total", flush=True)

    def evaluate(step, loss):
        res = dev_errors(model, processor, dev, refs)
        wer = {c: 100 * e / n for c, (e, n) in res.items()}
        row = {"step": step, "train_loss": loss, "dev_clean": wer["clean"], "dev_babble5": wer["babble5"],
               "dev_errors": sum(e for e, _ in res.values()), "lr": sched.get_last_lr()[0],
               "seconds": round(time.time() - t0)}
        print("  " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              flush=True)
        return row

    t0 = time.time()
    log = [evaluate(0, float("nan"))]                   # step 0 = original model
    best = log[0]["dev_errors"]
    save_best()
    set_train_mode(model, True)
    step, run_loss, n_loss = 0, 0.0, 0
    for epoch in range(args.epochs):
        train_set.epoch = epoch
        batches = duration_batches(train_df.duration.to_numpy(), args.batch_sec, rng)
        loader = DataLoader(train_set, batch_sampler=batches, collate_fn=collate,
                            num_workers=args.workers, persistent_workers=False)
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                loss = model(**batch).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()                 # fp16: loss x scale; bf16: unchanged
            scaler.unscale_(opt)                          # back to true gradients before clipping
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)                              # fp16: skips the step if a gradient is inf/nan
            scaler.update()
            sched.step()
            step += 1
            if math.isfinite(loss.item()):
                run_loss += loss.item()
                n_loss += 1
            if step % 25 == 0:
                print(f"epoch {epoch} step {step}/{total} loss {run_loss / max(n_loss, 1):.4f} "
                      f"mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            if step % args.eval_every == 0 or step == total:
                row = evaluate(step, run_loss / max(n_loss, 1))
                run_loss, n_loss = 0.0, 0
                log.append(row)
                pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
                if row["dev_errors"] < best:
                    best = row["dev_errors"]
                    save_best()
                    print(f"  -> new best at step {step}", flush=True)
            if step >= total:
                break
        if step >= total:
            break

    pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
    b = min(log, key=lambda r: r["dev_errors"])
    print(f"done. best step {b['step']}: dev clean {b['dev_clean']:.2f}%, babble5 {b['dev_babble5']:.2f}% "
          f"(step 0: {log[0]['dev_clean']:.2f}% / {log[0]['dev_babble5']:.2f}%) -> {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
