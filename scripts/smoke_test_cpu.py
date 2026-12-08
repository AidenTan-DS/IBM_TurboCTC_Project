"""smoke_test_cpu.py -- check the model runs on a machine without a GPU.

Same check as smoke_test.py, but the model is loaded on the CPU in
float32 and the speed test uses CPU timing only. smoke_test.py stops
at its timing step on CPU-only machines because it calls
torch.cuda functions.

float32 rather than the default bfloat16: on many CPUs bfloat16 is
about 20x slower and gave word-for-word the same transcripts.

Usage (from the project root):
    uv run python scripts/smoke_test_cpu.py
"""
import io
import time

import librosa
import soundfile as sf
import torch
import yaml
from datasets import Audio, load_dataset
from transformers import AutoModelForCTC, AutoProcessor

N_RUNS = 10

# ---- 1. Load the model on the CPU in float32 ----
cfg = yaml.safe_load(open("configs/model.yaml"))
processor = AutoProcessor.from_pretrained(cfg["model_id"],
                                          revision=cfg["revision"])
model = AutoModelForCTC.from_pretrained(
    cfg["model_id"], revision=cfg["revision"], dtype=torch.float32,
).to("cpu").eval()
print("device", model.device, "dtype", model.dtype,
      "| threads", torch.get_num_threads())

# ---- 2. One test clip ----
sr = processor.feature_extractor.sampling_rate
ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean",
                  split="validation")
ds = ds.cast_column("audio", Audio(decode=False))
a = ds[0]["audio"]
src = io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"]
audio, r = sf.read(src, dtype="float32")
if r != sr:
    audio = librosa.resample(audio, orig_sr=r, target_sr=sr)
ref = ds[0]["text"]

inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
inputs = inputs.to(model.device, dtype=model.dtype)

# ---- 3. Transcribe: built-in decode vs. our greedy CTC decode ----
with torch.no_grad():
    out = model.generate(**inputs)
    logits = model(**inputs).logits
pred = processor.batch_decode(out, skip_special_tokens=True)[0]
ids = logits.argmax(-1)[0].tolist()
collapsed = [t for i, t in enumerate(ids)
             if t != 0 and (i == 0 or t != ids[i - 1])]
mine = processor.tokenizer.decode(collapsed, skip_special_tokens=True)
print("REF :", ref)
print("PRED:", pred)
print("MINE:", mine, "| same:", mine.strip() == pred.strip())
print("logits", tuple(logits.shape),
      "| blank frac", sum(t == 0 for t in ids) / len(ids))

# ---- 4. Speed on the CPU (one warm-up, then the mean of N_RUNS) ----
dur = len(audio) / sr
with torch.no_grad():
    model(**inputs)
    t0 = time.perf_counter()
    for _ in range(N_RUNS):
        model(**inputs)
el = (time.perf_counter() - t0) / N_RUNS
print(f"audio {dur:.2f}s | forward {el * 1000:.1f} ms | RTF {el / dur:.4f}")
