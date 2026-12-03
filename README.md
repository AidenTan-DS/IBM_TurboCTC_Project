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
notebooks/                 exploration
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
