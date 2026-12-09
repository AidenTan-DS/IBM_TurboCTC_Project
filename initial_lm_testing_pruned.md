# Initial LM testing (pruned 3-gram)

## Original terminal results

```
(base) PS C:\Users\jason\Downloads\IBM_Capstone\IBM_TurboCTC_Project> .venv\Scripts\python.exe scripts\run_attempt_pruned3gram.py --conds clean babble_5dB --limit 10 --lm 1e-7

LM: 3-gram.pruned.1e-7
lowercasing 3-gram.pruned.1e-7.arpa.gz
Loading the LM will be faster if you build a binary file.
Reading C:\Users\jason\Downloads\IBM_Capstone\IBM_TurboCTC_Project\data\lm\3-gram.pruned.1e-7.lowercase.arpa
----5---10---15---20---25---30---35---40---45---50---55---60---65---70---75---80---85---90---95--100
****************************************************************************************************
UNK token ▁⁇▁ not found, is this a mistake?
clean        LM 1e-7   greedy  7.43%  lm  8.11%  delta +0.68  (20 utts)
babble_5dB   LM 1e-7   greedy  9.46%  lm 10.36%  delta +0.90  (20 utts)
  lm  condition  n_utts  wer_greedy  wer_lm  wer_delta  wer_greedy_podcast  wer_lm_podcast  wer_greedy_youtube  wer_lm_youtube  sub_lm  del_lm  ins_lm    rtf  decode_rtf  alpha  beta  beam  peak_mem_gb device
1e-7      clean      20      7.4324  8.1081     0.6757              5.8480          5.8480              8.44249          9.5238  4.0541  2.9279  1.1261 2.9052      0.0061    0.5   1.0    32          NaN    cpu
1e-7 babble_5dB      20      9.4595 10.3604     0.9009              8.1871          8.7719             10.2564         11.3553  5.4054  4.0541  0.9009 3.1935      0.0070    0.5   1.0    32          NaN    cpu

Elapsed: 18 min 5.24 sec
(base) PS C:\Users\jason\Downloads\IBM_Capstone\IBM_TurboCTC_Project> .venv\Scripts\python.exe scripts\run_attempt_pruned3gram.py --limit 10 --lm
usage: run_attempt_pruned3gram.py [-h] [--conds CONDS [CONDS ...]] [--limit LIMIT] [--lm {1e-7,3e-7,both}] [--alpha ALPHA]
                                  [--beta BETA] [--beam BEAM]
run_attempt_pruned3gram.py: error: argument --lm: expected one argument
(base) PS C:\Users\jason\Downloads\IBM_Capstone\IBM_TurboCTC_Project> .venv\Scripts\python.exe scripts\run_attempt_pruned3gram.py --limit 10 --lm both

LM: 3-gram.pruned.1e-7
Loading the LM will be faster if you build a binary file.
Reading C:\Users\jason\Downloads\IBM_Capstone\IBM_TurboCTC_Project\data\lm\3-gram.pruned.1e-7.lowercase.arpa
----5---10---15---20---25---30---35---40---45---50---55---60---65---70---75---80---85---90---95--100
****************************************************************************************************
UNK token ▁⁇▁ not found, is this a mistake?
clean        LM 1e-7   greedy  7.43%  lm  8.11%  delta +0.68  (20 utts)
babble_10dB  LM 1e-7   greedy  7.88%  lm  8.11%  delta +0.23  (20 utts)
babble_5dB   LM 1e-7   greedy  9.46%  lm 10.36%  delta +0.90  (20 utts)
music_10dB   LM 1e-7   greedy  7.88%  lm  8.56%  delta +0.68  (20 utts)
music_5dB    LM 1e-7   greedy  8.11%  lm  9.01%  delta +0.90  (20 utts)
noise_10dB   LM 1e-7   greedy  7.66%  lm  8.56%  delta +0.90  (20 utts)
1e-7  music_10dB      20      7.8829  8.5586     0.6757              7.6023          7.6023              8.0586          9.1575  4.7297  2.9279  0.9009  4.4406      0.0082    0.5   1.0    32          NaN    cpu
1e-7   music_5dB      20      8.1081  9.0090     0.9009              7.0175          7.6023              8.7912          9.8901  5.1802  2.9279  0.9009  4.3127      0.0075    0.5   1.0    32          NaN    cpu
1e-7  noise_10dB      20      7.6577  8.5586     0.9009              7.0175          7.6023              8.0586          9.1575  4.5045  3.1532  0.9009 18.8132      0.0060    0.5   1.0    32          NaN    cpu
1e-7   noise_5dB      20      9.0090  9.6847     0.6757              8.1871          7.0175              9.5238         11.3553  5.4054  3.3784  0.9009  1.3669      0.0034    0.5   1.0    32          NaN    cpu

LM: 3-gram.pruned.3e-7
downloading https://www.openslr.org/resources/11/3-gram.pruned.3e-7.arpa.gz
lowercasing 3-gram.pruned.3e-7.arpa.gz
Loading the LM will be faster if you build a binary file.
Reading C:\Users\jason\Downloads\IBM_Capstone\IBM_TurboCTC_Project\data\lm\3-gram.pruned.3e-7.lowercase.arpa
----5---10---15---20---25---30---35---40---45---50---55---60---65---70---75---80---85---90---95--100
****************************************************************************************************
UNK token ▁⁇▁ not found, is this a mistake?
clean        LM 3e-7   greedy  7.43%  lm  8.56%  delta +1.13  (20 utts)
babble_10dB  LM 3e-7   greedy  7.88%  lm  8.33%  delta +0.45  (20 utts)
babble_5dB   LM 3e-7   greedy  9.46%  lm 10.59%  delta +1.13  (20 utts)
music_10dB   LM 3e-7   greedy  7.88%  lm  8.56%  delta +0.68  (20 utts)
music_5dB    LM 3e-7   greedy  8.11%  lm  9.01%  delta +0.90  (20 utts)
noise_10dB   LM 3e-7   greedy  7.66%  lm  8.78%  delta +1.13  (20 utts)
noise_5dB    LM 3e-7   greedy  9.01%  lm  9.91%  delta +0.90  (20 utts)
  lm   condition  n_utts  wer_greedy  wer_lm  wer_delta  wer_greedy_podcast  wer_lm_podcast  wer_greedy_youtube  wer_lm_youtube  sub_lm  del_lm  ins_lm    rtf  decode_rtf  alpha  beta  beam  peak_mem_gb device
3e-7       clean      20      7.4324  8.5586     1.1261              5.8480          6.4327              8.4249          9.8901  4.2793  3.1532  1.1261 1.3985      0.0037    0.5   1.0    32          NaN    cpu
3e-7 babble_10dB      20      7.8829  8.3333     0.4505              7.0175          7.0175              8.4249          9.1575  4.7297  2.7027  0.9009 1.4386      0.0035    0.5   1.0    32          NaN    cpu
3e-7  babble_5dB      20      9.4595 10.5856     1.1261              8.1871          8.7719             10.2564         11.7216  5.8559  3.8288  0.9009 1.4162      0.0028    0.5   1.0    32          NaN    cpu
3e-7  music_10dB      20      7.8829  8.5586     0.6757              7.6023          7.6023              8.0586          9.1575  4.7297  2.9279  0.9009 1.4188      0.0035    0.5   1.0    32          NaN    cpu
3e-7   music_5dB      20      8.1081  9.0090     0.9009              7.0175          7.6023              8.7912          9.8901  5.1802  2.9279  0.9009 1.4203      0.0035    0.5   1.0    32          NaN    cpu
3e-7  noise_10dB      20      7.6577  8.7838     1.1261              7.0175          7.6023              8.0586          9.5238  4.7297  3.1532  0.9009 1.4330      0.0036    0.5   1.0    32          NaN    cpu
3e-7   noise_5dB      20      9.0090  9.9099     0.9009              8.1871          7.6023              9.5238         11.3553  5.6306  3.3784  0.9009 1.4649      0.0035    0.5   1.0    32          NaN    cpu

Elapsed: 122 min 27.23 sec
```

## Explanation

In these runs the 3-gram plus beam search is **slightly worse** than greedy. That is a real result, but it is a **small, noisy, untuned** one — not proof that language models cannot help.

## What you actually ran

`--limit 10` is **10 clips per source** (podcast + YouTube), so **20 clips**, not 10. That is why every line says `(20 utts)`.

`--lm` must be `1e-7`, `3e-7`, or `both`. Bare `--lm` failed because argparse expected one of those values.

`--lm both` ran the same 20 clips twice: first the larger 3-gram (`1e-7`), then the more pruned one (`3e-7`).

`device cpu` and `peak_mem_gb NaN` mean there was no GPU, so GPU memory was not recorded.

## How to read one line

```
clean   LM 1e-7   greedy  7.43%  lm  8.11%  delta +0.68  (20 utts)
```

| Piece | Meaning |
|---|---|
| `greedy` | Frozen TurboCTC, pick the best token every frame, merge repeats, drop blanks |
| `lm` | Same logits, then CTC **beam search** with the external 3-gram |
| `delta` | `wer_lm - wer_greedy`. **Positive = the LM made it worse.** The script says a negative delta would mean the 3-gram helped |
| `alpha=0.5`, `beta=1.0`, `beam=32` | Untuned defaults from the script |

On ~444 reference words, a **+0.68** delta is about **3 extra wrong words** on the whole set of 20 clips.

The 3e-7 model is **more pruned** (smaller) than 1e-7, so it is a bit worse still (deltas around **+0.45 to +1.13**).

## How beam search + the 3-gram were added

The acoustic model is **not** retrained. Each clip is forwarded once. Those scores (logits) are decoded two ways.

```mermaid
flowchart LR
  audio[Audio] --> turboctc[Frozen TurboCTC]
  turboctc --> logits[Logits]
  logits --> greedy[Greedy: argmax then collapse]
  logits --> beam["Beam search beam=32"]
  arpa["OpenSLR LibriSpeech 3-gram"] --> beam
  greedy --> werG[wer_greedy]
  beam --> werL[wer_lm]
```

In [`scripts/run_attempt_pruned3gram.py`](scripts/run_attempt_pruned3gram.py):

1. Load the pinned Granite CTC model (same as the baseline).
2. Download an OpenSLR LibriSpeech ARPA file, **lowercase** it, load it with KenLM through `pyctcdecode`.
3. `forward(audio)` → logits.
4. **Greedy:** argmax, drop blank id 0, collapse repeats.
5. **LM:** `decoder.decode_beams(logits, beam_width=32)`. The winning beam’s score is acoustic score + `alpha *` 3-gram score + `beta *` word-count bonus (`alpha=0.5`, `beta=1.0`).

That is **shallow fusion at decode time**. The 3-gram never sees the audio and never updates the 470M speech weights.

## Why the LM lost here

**1. Defaults were never tuned.** The file itself says `alpha`, `beta`, and `beam` are starting values and must be tuned on a **dev** set, not this test subset. `alpha=0.5` is a strong LM weight. If the LM is a poor match, that pulls the transcript **off** the acoustics.

**2. Domain mismatch.** The 3-gram is trained on **LibriSpeech audiobooks**. Your test clips are **GigaSpeech** podcasts and YouTube. Bookish English is a bad prior for conversational speech. In [`results/pruned3gram_1e-7/clean.pra`](results/pruned3gram_1e-7/clean.pra) the LM does things like drop `WANT` / `AND`, or change `THE` to `A` — typical “make it look like written English” edits.

**3. Token mismatch.** TurboCTC emits **BPE pieces** (`▁word`, punctuation). The OpenSLR file is a **word** 3-gram with no punctuation. The decoder is scoring two different alphabets. You also got:

```
UNK token ▁⁇▁ not found, is this a mistake?
```

That is Granite’s unknown-piece symbol. KenLM does not have it, so out-of-vocabulary handling is wrong.

**4. Sample is too small to decide.** 20 clips, one seed, one `(alpha, beta, beam)`. A 0.7-point WER bump can be a handful of words. The full 500-clip subset would be the real comparison.

One clip even shows the LM **helping** on a content word (`With` → `but` on `POD1000000005_S0000054`) while still losing overall because other clips got worse.

## Would another way of adding it work better?

Yes. The wiring (frozen CTC + external LM at decode) is standard. These knobs are the problem:

- **Tune `alpha` / `beta` on a held-out dev set**, never on these 20 or the 500 test clips. Try a **smaller `alpha`** first (for example 0.1–0.3) so the 3-gram only breaks ties.
- **Do not conclude from `--limit 10`.** Use the full subset after you pick hyperparameters.
- **Match the LM to the data** if you can (GigaSpeech/podcast text), instead of LibriSpeech.
- **Score words, not raw BPE:** map `▁` to spaces and skip punctuation when the n-gram is word-level, or train an LM over the model’s actual tokens.
- A **less pruned** 3-gram or 4-gram is usually better than `3e-7` if the domain is right. Here 1e-7 already beat 3e-7 slightly, which matches that.

Until those are done, “LM WER is higher than greedy” means: **this LibriSpeech 3-gram, at these untuned weights, on 20 GigaSpeech clips, did not help** — not that shallow fusion is a dead end.
