import io, time, yaml, torch, soundfile as sf, librosa
from datasets import load_dataset, Audio
from transformers import AutoProcessor, AutoModelForCTC

cfg = yaml.safe_load(open("configs/model.yaml"))
processor = AutoProcessor.from_pretrained(cfg["model_id"], revision=cfg["revision"])
model = AutoModelForCTC.from_pretrained(cfg["model_id"], revision=cfg["revision"], device_map="auto").eval()
print("device", model.device, "dtype", model.dtype)
print("processor", type(processor).__name__, "| tokenizer vocab", len(processor.tokenizer))

sr = processor.feature_extractor.sampling_rate
ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
ds = ds.cast_column("audio", Audio(decode=False))
def load(i):
    a = ds[i]["audio"]
    x, r = sf.read(io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"], dtype="float32")
    return librosa.resample(x, orig_sr=r, target_sr=sr) if r != sr else x
audio, ref = load(0), ds[0]["text"]

try:
    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
except Exception as e:
    print("return_tensors path failed:", e); inputs = processor(audio, sampling_rate=sr, device=model.device)
inputs = inputs.to(model.device, dtype=model.dtype)
print("input keys", list(inputs.keys()))

with torch.no_grad():
    out = model.generate(**inputs)
    logits = model(**inputs).logits
pred = processor.batch_decode(out, skip_special_tokens=True)[0]
ids = logits.argmax(-1)[0].tolist()
collapsed = [t for i, t in enumerate(ids) if t != 0 and (i == 0 or t != ids[i-1])]
mine = processor.tokenizer.decode(collapsed, skip_special_tokens=True)
print("REF :", ref); print("PRED:", pred); print("MINE:", mine, "| same:", mine.strip() == pred.strip())
print("logits", tuple(logits.shape), "| blank frac", sum(t == 0 for t in ids) / len(ids))

dur = len(audio) / sr
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    model(**inputs); torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(10): model(**inputs)
    torch.cuda.synchronize()
el = (time.perf_counter() - t0) / 10
print(f"audio {dur:.2f}s | forward {el*1000:.1f} ms | RTF {el/dur:.4f} | peak mem {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
