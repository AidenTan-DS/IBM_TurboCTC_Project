# Environment setup

The project uses **uv** to build its Python environment: a `.venv/`
folder inside the project.

Every command below is for **Git Bash** (a Linux-style terminal on
Windows, e.g. the terminal in VS Code), run from the project folder.
On Linux or macOS the commands are the same, except the environment's
Python is at `.venv/bin/python` instead of `.venv/Scripts/python`.

Nobody commits an environment: it is about 1 GB and only works on the
machine that built it. What is in git is the recipe (`requirements.txt`,
`requirements-lock.txt`), so each person rebuilds it
in a few minutes.

## Setup

**1. Install uv (once).**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

If that fails in Git Bash, run this in PowerShell instead, then reopen
the terminal:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Check: `uv --version`

**2. Go to the project folder.**

```bash
cd "/c/path/to/IBM_TurboCTC_Project"
```

**3. Create the environment and install packages.**

```bash
uv venv --python 3.12
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

- `uv venv` makes `.venv/` (git ignores it) and downloads Python 3.12 if
  needed.
- The second line installs the CPU-only PyTorch. With an NVIDIA GPU, use
  the CUDA command from https://pytorch.org instead.
- `torchaudio` is needed but missing from `requirements.txt`, so it is
  installed with `torch`.
- For the exact versions used in the baseline, install from
  `requirements-lock.txt` instead (GPU machines only: it pins CUDA
  builds).

**4. Use it.** Either call the environment's Python directly:

```bash
.venv/Scripts/python scripts/smoke_test.py
```

or activate it once per terminal, after which plain `python` works:

```bash
source .venv/Scripts/activate
python scripts/smoke_test.py
deactivate        # when done
```

In VS Code: Ctrl+Shift+P, "Python: Select Interpreter", pick `.venv`.

## Hugging Face login

GigaSpeech is gated, so each person uses their own account:

1. Accept the terms at
   https://huggingface.co/datasets/speechcolab/gigaspeech
2. Create a **Read** token at https://huggingface.co/settings/tokens
3. Log in and paste the token when asked (nothing shows while you
   paste). Answer `n` to "Add token as git credential?".

```bash
.venv/Scripts/hf.exe auth login
```

If Git Bash hangs at the prompt, press Ctrl+C and put `winpty` in front
of the command.

The token is saved in your user folder (`~/.cache/huggingface/token`),
outside the project, so git cannot pick it up; the scripts read it from
there. Never paste it into a file inside the project. `.env` and
`*.token` stay in `.gitignore` as a safety net.

## Data

```bash
# 500 GigaSpeech test clips (needs the login above)
.venv/Scripts/python scripts/make_subset.py

# MUSAN noise library, about 11 GB
mkdir -p data
curl -L -o data/musan.tar.gz https://www.openslr.org/resources/17/musan.tar.gz
tar -xzf data/musan.tar.gz -C data && rm data/musan.tar.gz
```

`data/` is in `.gitignore`; audio is never committed.

## Running on a CPU

- **Speed.** `run_baseline.py` loads the model in bfloat16, which is
  very slow on Intel CPUs (about 17 hours for 10 conditions). Loading it
  in float32 gave word-for-word identical transcripts on 20 test clips
  and was 22x faster (about 50 minutes). The 0 / -5 dB runs used a small
  wrapper, kept outside the repo, that loads the model in float32 and
  then runs the unchanged `run_baseline.py`.
- **summary.csv is overwritten.** `run_baseline.py` writes
  `results/baseline/summary.csv` with only the conditions it ran. Back
  it up first and append the new rows afterwards, or run every
  condition in one go.

For the experiment steps themselves, see the main `README.md`.
