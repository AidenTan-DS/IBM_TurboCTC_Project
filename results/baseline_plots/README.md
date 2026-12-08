# Noise robustness: WER against SNR

![WER against SNR](noise_curves.png)

Regenerate with:

```bash
.venv/bin/python scripts/plot_noise_curves.py
```

## What is plotted

| Series | Model | Test set | Source |
|---|---|---|---|
| 5 solid lines | `granite-speech-5.0-470m-turboctc`, greedy | GigaSpeech, 500 utts | `results/baseline/summary.csv` |
| 2 dashed lines | Parakeet-TDT-0.6B-v3, Canary-1B-v2 | LibriSpeech-clean + MUSAN music/noise | arXiv:2509.14128 Table 6, via `configs/published_noise.csv` |

**The two groups are on different test sets.** GigaSpeech is in-the-wild
podcast and YouTube audio (~9.6% clean); LibriSpeech-clean is studio
audiobook audio (~2% clean). The vertical gap in the left panel is mostly
corpus difficulty, not robustness. Compare the *shapes*, and use the right
panel for anything cross-model.

- **Left — absolute WER.** What each system actually scores.
- **Right — WER ÷ that series' own clean WER.** Removes the corpus
  difference. 1.0 means no degradation; 2.0 means twice the errors.

Published SNR 100 dB shares the "clean" tick: it is flat against 50 dB
(1.92 vs 1.92 for Parakeet), so it is effectively a clean reading.

## The numbers

TurboCTC 5.0, GigaSpeech (clean = 9.60):

| Condition | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---|---|---|
| MUSAN music | 9.97 | 10.77 | — | — |
| MUSAN noise | 10.03 | 10.77 | — | — |
| White noise | 11.09 | 12.94 | — | — |
| Babble, English | 11.22 | 15.13 | — | — |
| Babble, multilingual | 11.59 | 16.30 | — | — |

Published, LibriSpeech-clean + MUSAN music/noise:

| Model | 100 | 50 | 25 | 10 | 5 | 0 | −5 |
|---|---|---|---|---|---|---|---|
| Parakeet-TDT-0.6B-v3 | 1.92 | 1.92 | 1.96 | 2.15 | 2.62 | 4.82 | 12.21 |
| Canary-1B-v2 | 2.18 | 2.16 | 2.01 | 2.29 | 2.80 | 5.08 | 19.38 |

Every plotted point is also in `noise_curves.csv`, with its ratio to clean.

## Status: 0 dB and −5 dB are not measured yet

The published curves are flat from 100 dB down to 10 dB and only break at
0 and −5 dB — Canary goes 2.80 → 5.08 → 19.38. Our two SNRs (10 and 5 dB)
sit on the flat part of that curve, and both fall inside the −5…20 dB range
Granite 5.0 trained against (arXiv:2609.20104 §3.1, §3.3). So the current
figure cannot say whether TurboCTC has the same cliff.

Babble is the exception: at 5 dB it is already at 1.70× clean, well past
what music+noise does to either published model at the same SNR.

**No code change is needed to add the missing points** — `make_noisy.py`
and `run_baseline.py` already take arbitrary SNRs, and `run_baseline.py`
discovers new condition folders automatically.

On a machine with the GPU, `data/musan/` and `data/giga_test_subset/`
already set up (see the repo README):

```bash
.venv/bin/python scripts/make_noisy.py --kinds noise music babble babble_en white --snrs 0 -5
```

```bash
.venv/bin/python scripts/run_baseline.py
```

```bash
.venv/bin/python scripts/plot_noise_curves.py
```

The last command picks up whatever is in `summary.csv`, so the figure and
`noise_curves.csv` fill in on their own. Note that `run_baseline.py`
rewrites all of `results/baseline/`, so the 10 and 5 dB conditions are
re-decoded in the same pass.

Disk cost of the two new SNRs is roughly 2.1 GB, the same as the existing
10 and 5 dB sets.

## Figure conventions

- Solid + round markers: this repo. Dashed + square markers: published.
  Identity is never carried by colour alone.
- Line widths step down along the draw order, so series that land on the
  same values stay visible — MUSAN music and MUSAN noise are within 0.06
  WER of each other at 10 dB and identical at 5 dB, and music would
  otherwise be hidden underneath.
- Palette checked for colour-vision deficiency on the adjacent pairs
  (worst CVD ΔE 11.8, worst normal-vision ΔE 20.5). Four hues fall below
  3:1 contrast on white, so every line is directly labelled and the table
  above repeats the values.
