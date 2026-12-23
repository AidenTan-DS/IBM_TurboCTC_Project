# Noise Robustness of Granite Speech TurboCTC

IBM capstone project: how does `ibm-granite/granite-speech-5.0-470m-turboctc` behave under background noise, and can external language models (and fine-tuning) help?

## Results so far (RQ1 baseline)

Greedy decoding, GigaSpeech test subset (500 utterances, 56 min, 114 episodes). Full tables are in `results/baseline/summary.csv`.

| Condition | WER % (10 dB / 5 dB) |
|---|---|
| Clean | 9.60 |
| MUSAN noise | 10.03 / 10.77 |
| MUSAN music | 9.97 / 10.77 |
| White noise | 11.09 / 12.94 |
| Babble, English only | 11.22 / 15.13 |
| Babble, multilingual | 11.59 / 16.30 |

## Current status (before the break)

1. **Baseline (RQ1).** Greedy decoding on the 500-utterance GigaSpeech test subset (250 podcast and 250 YouTube) under MUSAN noise, music and babble, plus white noise, at 10 and 5 dB (table above).
2. **Babble is the worst case.** WER rises from 9.6% (clean) to 16.3% with multilingual babble at 5 dB; under multilingual babble the model sometimes switches language.
3. **Beam search + LM makes every condition slightly worse.** Beam 32, LibriSpeech 3-gram, α = 0.5, β = 1.0. Details are in `notebooks/Beam_Search + LM.ipynb`, section 4; the WER values below are computed from its S/D/I counts.

   | Condition (5 dB) | Greedy WER | Beam + LM WER | Change |
   |---|---|---|---|
   | Clean | 9.57 | 10.33 | +0.76 |
   | MUSAN noise | 10.75 | 11.41 | +0.66 |
   | Music | 10.75 | 11.62 | +0.87 |
   | White | 12.92 | 13.32 | +0.40 |
   | Babble, English | 15.10 | 16.46 | +1.36 |
   | Babble, multilingual | 16.28 | 17.70 | +1.42 |

4. **The increase comes from deletions** (notebook section 4.1).
   - Substitutions and insertions go down slightly, but deletions rise in every condition: +92 on clean and +282 under multilingual babble.
   - The LM breaks more utterances than it fixes (section 5). Under babble 5 dB it breaks 135 and fixes 41.
5. **Words the acoustic model was confident about are dropped** (section 6).
   - Example: "right" has a token probability of 0.94, but the LM removes it.
   - The decoder scores each beam as

     `score = log P_acoustic + α · log P_LM + β · (number of words) + unk_score_offset · (number of OOV words)`

     with α = 0.5, β = 1.0 and `pyctcdecode`'s default `unk_score_offset` = −10.
   - Every word outside the LM vocabulary gets a fixed −10 penalty, not scaled by α. Names, rare words and partial words the model is confident about are therefore pruned.

## Next steps

### LM (RQ2)

1. **Check OOV (out-of-vocabulary) handling.** How many hypothesis words are not in the LibriSpeech vocabulary, and how much does `unk_score_offset` contribute to the deletions?
2. **Sanity check.** Following the notebook, set α = 0, β = 0, `unk_score_offset` = 0 and beam = 1; the output should match greedy. It currently matches in 2,838 of 3,000 utterances, so the remaining 162 need to be explained first.
3. **Tuning on dev.** Tune beam size, α, β and `unk_score_offset` on a dev set built from the GigaSpeech dev split, never on test.
4. **In-domain LM.** Train a KenLM 4-gram on GigaSpeech training text (no overlap with test) and compare it with the LibriSpeech LM.
5. **Confidence gating.** Apply the LM only to low-confidence utterances, to find when adding the LM helps.
6. **N-best rescoring with Qwen.** Decode N-best lists without an LM, then rescore whole sentences with Qwen. This differs from beam search + LM, where the LM is applied during decoding.

### Fine-tuning (RQ3)

1. **Which method works best?** Compare LoRA on all layers, LoRA on the first 8 layers and LoRA on the last 8 layers, and full fine-tuning of selected top layers.
   - **Training data:** GigaSpeech XS (10 hours, with human transcripts), mixed on the fly with noise from the MUSAN **train** pool (`split="train"`) at 0–10 dB SNR. The test pool is never used for training.
   - **Checkpoint selection:** on the dev set.
2. **Does a LoRA generalize to other noise conditions?** Train one LoRA per training mix and test every LoRA on every noise condition:

   | Training mix | Clean | Noise | Music | White | Babble EN | Babble multi |
   |---|---|---|---|---|---|---|
   | 100% clean (control) | | | | | | |
   | 20% clean + 80% music | | | | | | |
   | 20% clean + 80% English babble | | | | | | |
   | 20% clean + 80% multilingual babble | | | | | | |

   Example question: does training on music also improve environmental (MUSAN) noise? The clean-only row separates noise robustness from simple adaptation to the GigaSpeech domain.
3. **Test on unseen noise sources** as well (e.g., babble made from other GigaSpeech speakers), so that gains are not just from matching the training noise.

## Project layout

```
configs/
  model.yaml               model id + pinned revision
  giga_test_subset.csv     the 500 test utterances (fixed, seed 42)
src/
  normalize.py             text normalization for WER (Whisper normalizer)
  noise.py                 noise selection + mixing at a given SNR
scripts/
  smoke_test.py            check the model runs on your machine
  make_subset.py           download the 500 test wavs from GigaSpeech
  make_noisy.py            create noisy versions of the subset
  run_baseline.py          greedy decoding + WER/RTF -> results/baseline/
notebooks/
  01_explore_model.ipynb   load the model (pinned revision) and transcribe sample audio
  02_explore_prob.ipynb    under babble, do English candidates keep a reasonable score? (Jeff's question)
  Beam_Search + LM.ipynb   beam search + KenLM vs. greedy: WER, S/D/I, fixed/broken, dropped words
results/baseline/          per-utterance .csv + .pra alignments + summary.csv
data/                      NOT in git (audio; re-create with the steps below)
```

## Do I need to run anything?

- **Only want to analyze results?** No setup needed. The per-utterance results are already in `results/baseline/` (open the `.csv` files with pandas or Excel).
- **Want to run the model?** Follow the setup for your computer below. You need about **25 GB** of free disk space (35 GB while MUSAN is downloading). An NVIDIA GPU is strongly recommended: on CPU the full run takes many hours.

| Your computer | Recommended way | Tested? |
|---|---|---|
| Windows + NVIDIA GPU | **Option A: WSL2 (Ubuntu)** | ✅ yes |
| Windows, no GPU | Option A (WSL2) or Option B, with `--limit` | Option B not tested |
| Mac (Apple Silicon or Intel) | **Option C** | not tested |
| Linux | Option A from step A3 | ✅ yes |

If something fails on Windows or Mac, send the error message to the group.

## Setup

### Option A: Windows with WSL2 (recommended; same as the baseline machine)

**A1. Install WSL2.** Open **PowerShell as Administrator**:

```powershell
wsl --install -d Ubuntu
```

Restart the computer when asked, then open **Ubuntu** from the Start menu and create a Linux username and password.

**A2. GPU driver.** If you have an NVIDIA GPU, install or update the normal **Windows** NVIDIA driver. Do **not** install a driver inside Ubuntu; WSL2 uses the Windows driver. Check inside Ubuntu:

```bash
nvidia-smi
```

**A3. Install uv and clone** (all commands from here on run inside the Ubuntu terminal)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
git clone https://github.com/AidenTan-DS/IBM_TurboCTC_Project.git ~/IBM_Capstone
cd ~/IBM_Capstone
```

Keep the project inside the Linux home folder (`~`), not under `/mnt/c/`; that is much faster.

**A4. Create the environment**

```bash
uv venv --python 3.12
uv pip install torch
uv pip install -r requirements.txt
```

Then continue with **Common steps** below, using `.venv/bin/python`.

### Option B: Windows without WSL (PowerShell, not tested)

**B1. Install Git and uv.** Install [Git for Windows](https://git-scm.com/download/win), then in PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen PowerShell.

**B2. Clone and create the environment**

```powershell
git clone https://github.com/AidenTan-DS/IBM_TurboCTC_Project.git IBM_Capstone
cd IBM_Capstone
uv venv --python 3.12
```

**B3. Install PyTorch.** Go to [pytorch.org](https://pytorch.org/get-started/locally/), choose *Windows / Pip / Python / CUDA* (or *CPU* without an NVIDIA GPU), and run the command it shows with `uv pip` instead of `pip3`. For example:

```powershell
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Without `--index-url`, Windows gets the CPU-only version.

**B4. Install the rest**

```powershell
uv pip install -r requirements.txt
```

**Differences in the common steps on Windows (PowerShell):**

| Common steps say | On Windows, use |
|---|---|
| `.venv/bin/python scripts/xxx.py` | `.venv\Scripts\python.exe scripts\xxx.py` |
| `.venv/bin/hf auth login` | `.venv\Scripts\hf.exe auth login` |
| MUSAN download (step 4) | see the PowerShell block in step 4 |

### Option C: Mac (not tested)

Macs have no NVIDIA GPU, so the model runs on the CPU (or possibly on the Apple GPU). Small runs work; full runs are slow.

**C1. Install Git and uv.** In Terminal:

```bash
xcode-select --install                               # installs git (skip if already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen Terminal.

**C2. Clone and create the environment**

```bash
git clone https://github.com/AidenTan-DS/IBM_TurboCTC_Project.git ~/IBM_Capstone
cd ~/IBM_Capstone
uv venv --python 3.12
uv pip install torch
uv pip install -r requirements.txt
```

**C3. If the model fails on the Apple GPU (MPS)** with an error about an unsupported operation, run scripts with the CPU fallback enabled:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python scripts/smoke_test.py
```

The common steps are the same on Mac, except MUSAN is downloaded with `curl` (see step 4).

## Common steps (all platforms)

**1. Hugging Face access** (each person uses their own account)

- Create a free account on [huggingface.co](https://huggingface.co), then request access to the gated dataset [speechcolab/gigaspeech](https://huggingface.co/datasets/speechcolab/gigaspeech). Approval can take a while, so do this early.
- Create an access token (Settings → Access Tokens, type *Read*), then log in and paste it when asked:

```bash
.venv/bin/hf auth login
```

**Never put a token in code, notebooks, chat, or git.**

**2. Check the model runs**

```bash
.venv/bin/python scripts/smoke_test.py
```

It should print a transcription, `same: True`, and an RTF.

**3. Download the test audio** (~3.9 GB is streamed; only the 500 wavs, ~100 MB, are kept)

```bash
.venv/bin/python scripts/make_subset.py
```

**4. Download MUSAN** (11 GB, CC BY 4.0) into `data/musan/`

Linux / WSL2:

```bash
mkdir -p data
wget -O data/musan.tar.gz https://www.openslr.org/resources/17/musan.tar.gz
tar -xzf data/musan.tar.gz -C data && rm data/musan.tar.gz
```

Mac:

```bash
mkdir -p data
curl -L -o data/musan.tar.gz https://www.openslr.org/resources/17/musan.tar.gz
tar -xzf data/musan.tar.gz -C data && rm data/musan.tar.gz
```

Windows PowerShell:

```powershell
mkdir data
curl.exe -L -o data\musan.tar.gz https://www.openslr.org/resources/17/musan.tar.gz
tar -xzf data\musan.tar.gz -C data
del data\musan.tar.gz
```

The download is slow (often 1–3 MB/s, 1–3 hours). Afterwards you should have `data/musan/noise`, `data/musan/music`, and `data/musan/speech`.

**5. Create the noisy test sets** (~2.1 GB)

```bash
.venv/bin/python scripts/make_noisy.py --kinds noise music babble babble_en white
```

Everything is seeded, so every machine produces identical files. Don't send audio around.

## Run the baseline

```bash
.venv/bin/python scripts/run_baseline.py                                # all conditions (~5 min on GPU)
.venv/bin/python scripts/run_baseline.py --conds clean babble_5dB       # selected conditions
.venv/bin/python scripts/run_baseline.py --limit 10                     # quick test: 10 per source
```

Without a GPU, use `--limit` or `--conds`: the full run would take many hours (CPU is about 200x slower). The `device` column in `summary.csv` shows whether the GPU (`cuda:0`) or CPU was used. Report speed (RTF) only from GPU runs.

**Running these into your own results folder:** `run_baseline.py` overwrites `results/baseline/`. If you only want to try it, run it and then use `git checkout results/` to restore the shared results.

Outputs in `results/baseline/`:

- `<condition>.csv`: one row per utterance (ref, hyp, normalized text, S/D/I counts, confidence, time)
- `<condition>.pra`: sclite-style alignment per utterance (errors in UPPERCASE)
- `summary.csv`: one row per condition (WER overall / podcast / youtube, S/D/I rates, RTF, memory)

## Conventions (please keep these so results stay comparable)

- Score with `src/normalize.py`; WER is corpus-level (total errors / total reference words).
- New experiments write to `results/<experiment>/` in the same format as `results/baseline/`.
- Tune anything (beam size, LM weights, fine-tuning settings) on a **dev** set, never on the test subset.
- Fine-tuning noise must use `split="train"` in `src/noise.py`; testing uses the default `split="test"`.

## Noise conditions

| Kind | Source | Notes |
|---|---|---|
| `noise` | MUSAN noise | seen in training (tech report) |
| `music` | MUSAN music | |
| `babble` | 6 MUSAN speech talkers, equal loudness | multilingual |
| `babble_en` | same, English talkers only | us-gov + English librivox |
| `white` | generated Gaussian noise | |

Each MUSAN source is split 50/50 into test/train file pools (seed 42), so test noise recordings are never used for training.

## PyTorch versions by device

These stacks are not interchangeable. Use one environment per device family.

| Device | PyTorch stack | Load path | dtype |
|---|---|---|---|
| NVIDIA GPU | Locked baseline: `torch==2.14.1+cu130`. README setup also shows the CUDA wheel index `https://download.pytorch.org/whl/cu128`. | `device_map="auto"` selects `cuda:0` when CUDA is available, or `.to("cuda")`. | `bfloat16` is the usual NVIDIA choice |
| CPU | CPU wheel, or the CUDA build falling back to CPU when CUDA is absent. The current Windows notebook run printed `device: cpu`. This machine’s `.venv` currently reports `torch 2.11.0+cu128` with `torch.cuda.is_available() == False`. | `.to("cpu")` | `float32` |

`notebooks/02_domain_4gram_comp.ipynb` loads TurboCTC on CPU. A commented NVIDIA load cell is kept for CUDA machines. KenLM, `pyctcdecode`, noise mixing, and 4-gram training stay on CPU on every device.

This TurboCTC stack cannot run on Intel Iris Xe or other DirectML-only GPUs such as **AMD Radeon Graphics** (including Radeon RX cards on Windows without a ROCm PyTorch build), **Qualcomm Adreno**, and Intel UHD Graphics. Granite Speech 5 TurboCTC needs `transformers>=5.16`, and that Transformers line needs a newer Torch than the published DirectML wheels (`torch==2.4.1`). Record the GPU model, `torch` version, and `transformers` version so a later rerun can tell a hardware limit from a package-stack limit.

## Initial GigaSpeech 4-gram findings

These numbers come from the latest CPU run of `notebooks/02_domain_4gram_comp.ipynb`. The run used `N_PER_SOURCE = 50`, frozen TurboCTC logits, and the untuned decoder settings `alpha=0.5`, `beta=1.0`, beam 32. Coverage was 20 utterances for `clean`, `noise_5dB`, `music_5dB`, and `babble_5dB`, and 100 utterances for `white_5dB` and `babble_en_5dB` (280 total). The four 20-utterance conditions are capped by the current `results/baseline/` CSV row counts.

| Condition | Utts | Words | Greedy | Libri 3-gram | Giga 4-gram |
|---|---|---|---|---|---|
| clean | 20 | 444 | 7.21 | 6.98 | 7.21 |
| noise_5dB | 20 | 444 | 8.78 | 8.56 | 8.56 |
| music_5dB | 20 | 444 | 7.66 | 8.33 | 8.11 |
| white_5dB | 100 | 1928 | 9.08 | 9.54 | 9.28 |
| babble_en_5dB | 100 | 1928 | 11.36 | 11.77 | 11.26 |
| babble_5dB | 20 | 444 | 9.23 | 9.68 | 9.91 |

1. **GigaSpeech 4-gram vs greedy is mixed.** WER improved on `noise_5dB` (8.78 → 8.56) and `babble_en_5dB` (11.36 → 11.26), tied on clean (7.21), and worsened on music (7.66 → 8.11), white (9.08 → 9.28), and multilingual babble (9.23 → 9.91).
2. **GigaSpeech beats LibriSpeech on the noisier in-domain rows, not everywhere.** The 4-gram is better on music (8.11 vs 8.33), white (9.28 vs 9.54), and English babble (11.26 vs 11.77); tied on `noise_5dB`; worse on clean (7.21 vs 6.98) and `babble_5dB` (9.91 vs 9.68).
3. **The extra errors are mostly deletions.** Versus greedy, the 4-gram cuts substitutions in 5 of 6 conditions, but deletions rise on white (+10), English babble (+17), and multilingual babble (+5). LibriSpeech shows the same deletion pattern, often more strongly.
4. **The 4-gram breaks more utterances than it fixes.** Across 280 clips it broke 37, fixed 28, and left 215 unchanged. On `babble_5dB` it broke 3 and fixed 0.
5. **These numbers are still a partial, untuned test run.** Four conditions are capped at 20 baseline rows, `beam1` matched greedy on only 275 of 280 utterances, and alpha/beta were not tuned on dev.
