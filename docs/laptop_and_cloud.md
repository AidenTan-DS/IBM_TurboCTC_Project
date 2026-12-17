# Working without a local NVIDIA GPU (laptop + cloud GPU)

Branch `Aiden`. Split of work:

| Work | Where | Needs |
|---|---|---|
| LM decoding, α/β/`unk_score_offset` tuning, OOV analysis, confidence gating, N-best export, analysis | **Laptop (CPU)** | log-prob cache + `requirements-laptop.txt` (no PyTorch, no audio) |
| LoRA fine-tuning, running the model, Qwen rescoring, building a KenLM | **Cloud GPU** (Colab / Kaggle) | `notebooks/cloud_gpu_lora.ipynb` |
| Final test-set evaluation and RTF | The RTX 3060 Ti desktop | full setup (README) |

## 1. Laptop setup (~2–3 GB of disk)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # then reopen the terminal
git clone -b Aiden https://github.com/AidenTan-DS/IBM_TurboCTC_Project.git ~/IBM_Capstone
cd ~/IBM_Capstone
uv venv --python 3.12
uv pip install -r requirements-laptop.txt
```

Then copy the cache folder (from Google Drive) to `data/cache/base/` so that you have
`data/cache/base/dev/*.npz|csv` and `data/cache/base/test/*.npz|csv`, plus the LM files in `data/lm/`.

Check it works (prints greedy WER per condition; should show clean = 10.52 on dev):

```bash
.venv/bin/python scripts/wer_from_cache.py data/cache/base/dev
```

## 2. The log-prob cache

`scripts/cache_logprobs.py` ran the model once and saved, for every frame, the top-128 tokens and
their log-probs (`src/logprob_cache.py` explains the format). Conditions: clean + noise / music /
babble / babble_en / white at 10, 5 and 0 dB, for

- `dev`: 200 GigaSpeech dev utterances, noise from the **dev** noise pool (use this for all tuning)
- `test`: the 500-utterance test subset, noise from the **test** pool (use once, for reporting)

**Keep the test cache off the laptop while tuning.** Only download `data/cache/base/dev/`; fetch
`test/` once every setting (beam size, α, β, `unk_score_offset`, gating threshold, LoRA run) has
been fixed on dev, and run it once for the final numbers.

```python
from src.logprob_cache import load_condition, dense, load_vocab
meta, utts = load_condition("data/cache/base/dev", "babble_5dB")   # meta: ref, greedy, conf, aid, ...
full = dense(*utts[0])            # [frames, 16384] log-probs, ready for pyctcdecode (after the
                                  # label merge used in notebooks/Beam_Search + LM.ipynb)
```

The greedy text in the cache keeps real repeated words (`group_tokens=False`); it matches
`run_baseline.py` on this branch.

## 3. Cloud GPU (Colab or Kaggle)

Open `notebooks/cloud_gpu_lora.ipynb` in Colab (*File → Open notebook → GitHub*, branch `Aiden`) or
upload it to Kaggle. It downloads GigaSpeech XS + dev and MUSAN inside the cloud machine, trains a
LoRA, caches its dev output and saves the checkpoint + cache to Google Drive (Colab) or the
notebook output (Kaggle). Use your own Hugging Face token as a secret named `HF_TOKEN`; never paste
it into a cell.

**Precision.** The free T4 / P100 GPUs have no bf16. The scripts detect this: `finetune.py` then
trains in fp16 (fp32 weights + GradScaler; tested on the desktop: same learning curve as bf16,
~7 GB at `--batch-sec 60`) and `cache_logprobs.py` runs in fp32. bf16 and fp32 caches of the same
model differ by up to ~0.2 WER points, so compare a cloud LoRA cache only with a base cache made
in the same precision (the notebook saves one, `base_dev_float32`); `wer_from_cache.py --vs` warns
when the precisions differ.

Training mixtures are set with `finetune.py --mix`, for example
`clean=1` (control), `clean=0.2,music=0.8`, `clean=0.2,babble_en=0.8`, `clean=0.2,babble=0.8`.

Compare a LoRA with the original model on dev (laptop or cloud):

```bash
.venv/bin/python scripts/wer_from_cache.py data/cache/base/dev --vs data/cache/<RUN>/dev
```

## 4. Noise pools

`src/noise.py` splits each MUSAN source into **test** (50%), **train** (40%) and **dev** (10%) pools.
Training uses only `train`, tuning and checkpoint selection only `dev`, reporting only `test`.
The test pool did not change when the dev pool was added, so `data/noisy/` and
`results/baseline/` are still valid.
