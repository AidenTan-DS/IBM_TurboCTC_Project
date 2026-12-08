# Noise robustness: WER against SNR

![WER against SNR](noise_curves.png)

Regenerate with:

```bash
uv run python scripts/plot_noise_curves.py
```

The script reads `results/baseline/summary.csv` and
`configs/published_noise.csv` and writes `noise_curves.png` and
`noise_curves.csv` to this folder. Every plotted point is in
`noise_curves.csv`, with its ratio to clean.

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

- **Left: absolute WER.** What each system actually scores.
- **Right: WER ÷ that series' own clean WER.** Removes the corpus
  difference. 1.0 means no degradation; 2.0 means twice the errors.

Published SNR 100 dB shares the "clean" tick: it is flat against 50 dB
(1.92 vs 1.92 for Parakeet), so it is effectively a clean reading.

## The numbers

TurboCTC 5.0, GigaSpeech (clean = 9.60):

| Condition | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---|---|---|
| MUSAN music | 9.97 | 10.77 | 13.92 | 27.80 |
| MUSAN noise | 10.03 | 10.77 | 12.20 | 16.64 |
| White noise | 11.09 | 12.94 | 16.90 | 27.72 |
| Babble, English | 11.22 | 15.13 | 31.99 | 77.23 |
| Babble, multilingual | 11.59 | 16.30 | 35.18 | 79.62 |

Published, LibriSpeech-clean + MUSAN music/noise:

| Model | 100 | 50 | 25 | 10 | 5 | 0 | −5 |
|---|---|---|---|---|---|---|---|
| Parakeet-TDT-0.6B-v3 | 1.92 | 1.92 | 1.96 | 2.15 | 2.62 | 4.82 | 12.21 |
| Canary-1B-v2 | 2.18 | 2.16 | 2.01 | 2.29 | 2.80 | 5.08 | 19.38 |

## Findings

- The published curves are flat from 100 dB down to 10 dB and only break
  at 0 and −5 dB (Canary: 2.80 → 5.08 → 19.38).
- TurboCTC shows the same cliff, and for babble it is much steeper:
  16.3 → 35.2 → 79.6, about 8× clean at −5 dB. Babble is already 1.70×
  clean at 5 dB, well past what music+noise does to either published
  model at the same SNR.
- MUSAN noise stays mild (1.7× clean at −5 dB); music and white noise
  land near 2.9×.
- 10 and 5 dB fall inside the −5 to 20 dB range Granite 5.0 trained
  against (arXiv:2609.20104 §3.1, §3.3); 0 and −5 dB show where that
  training stops protecting it.

## How the 0 and −5 dB rows were made

```bash
uv run python scripts/make_noisy.py --kinds noise music babble babble_en white --snrs 0 -5
uv run python scripts/run_baseline.py --conds noise_0dB noise_-5dB music_0dB music_-5dB babble_0dB babble_-5dB babble_en_0dB babble_en_-5dB white_0dB white_-5dB
```

They were decoded on a CPU in float32, not on the GPU in bfloat16 (a
small wrapper outside the repo loaded the model in float32 and then ran
the unchanged `run_baseline.py`). On 20 clean clips this gave
word-for-word identical transcripts to the GPU `clean.csv`, so WER is
comparable; RTF and peak memory are not (those rows in `summary.csv` say
`device = cpu`). `run_baseline.py` rewrites `summary.csv` with only the
conditions it ran, so the 10 new rows were appended to the existing 11.

## Reading the figure

Solid lines with round markers are this repo; dashed lines with square
markers are published. Line widths step down so overlapping series stay
visible (MUSAN music and MUSAN noise are identical at 5 dB), and every
line is labelled directly.

# Acoustic confidence against error rate

![Confidence against WER](confidence_vs_wer.png)

Regenerate with:

```bash
uv run python scripts/plot_confidence.py
```

No model run is needed. `run_baseline.py` already saves, for every clip,
the model's confidence (`conf`: the average top probability over the
frames that are not blank) and its word errors. The script reads those
per-clip files in `results/baseline/` and writes
`confidence_vs_wer.png` and `confidence_summary.csv` to this folder.

- **Left: mean confidence per noise type, clean to −5 dB.** Does the
  model notice that the audio is getting worse?
- **Right: WER of clips grouped by their confidence** (10 equal-sized
  groups over all clips, one line per noise level). When the model is
  less sure, is it more often wrong?

`confidence_summary.csv` has, per condition, the WER, the mean and
median confidence, and the Spearman correlation between a clip's
confidence and its WER (−1 means lower confidence always goes with more
errors; 0 means no relation).

## Findings

- Confidence does fall with noise, in the same order as WER: babble
  drops from 0.96 (clean) to about 0.65 at −5 dB, music and white noise
  to about 0.85, MUSAN noise only to 0.92.
- Low confidence goes with high error. Over all 10,500 clips the
  Spearman correlation is −0.72; within one condition it ranges from
  −0.38 (clean) to −0.82 (white noise, −5 dB). The least confident tenth
  of clips at −5 dB has WER above 80%, the most confident tenth about 5%.
- So the model is not blindly overconfident: its confidence is a usable
  warning signal, and a confidence threshold could decide when to bring
  in a language model or another system. It is still high in absolute
  terms (the median clip stays above 0.9 for every noise type down to
  5 dB), so a threshold would need to be set from data like this, not at
  an intuitive value like 0.5.
