"""
noise.py — Reproducible background-noise mixing for noise-robustness experiments.

Noise kinds:
    noise      one clip from musan/noise   (environmental and technical noise)
    music      one clip from musan/music
    babble     N_BABBLE clips from musan/speech, overlapped at equal loudness (multilingual)
    babble_en  same as babble, but English talkers only (musan/speech/us-gov + English librivox)
    white      Gaussian white noise, generated (no files)

Train/dev/test separation: each MUSAN source's files are split once, with a fixed seed, into a
"test" pool (50%) and the rest; the rest is split again into "train" (80% of it) and "dev"
(20% of it). Evaluation uses only the test pool, so no noise recording used for testing is
ever used for fine-tuning or tuning. The dev pool is for the dev set (tuning LM weights,
choosing checkpoints), so dev noise is also never seen in training. babble_en uses the
English files of the babble pools, so it keeps the same split.
(Added 2026-12-17: the test pool is unchanged by the dev split, so data/noisy/ and
results/baseline/ stay valid. Before that date "train" meant the whole non-test half.)

Reproducibility: the noise chosen for an utterance depends only on (segment_id, kind, seed),
not on processing order. The same noise segment is used at every SNR; only its level changes.

Format check: every noise file must be SR Hz mono (same as the speech). A mismatch raises
an error instead of silently mixing at the wrong speed; resample such files offline first.

Usage:
    from src.noise import get_noise, mix
    noise, info = get_noise("babble", len(speech), segment_id)   # info = source files + offsets
    noisy = mix(speech, noise, snr_db=5)
"""
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

# ---- Settings ----
MUSAN_DIR = Path(__file__).resolve().parents[1] / "data" / "musan"
SR = 16000                   # required sample rate (Hz) for speech and noise
SEED = 42
TEST_FRACTION = 0.5          # share of each source's files reserved for testing
DEV_FRACTION = 0.2           # share of the non-test files reserved for the dev set
N_BABBLE = 6                 # talkers per babble mixture
MIN_RMS = 1e-4               # reject near-silent noise crops

_SOURCE_DIRS = {"noise": "noise", "music": "music", "babble": "speech"}
_pools = {}                  # cache: (kind, split) -> list of files


def rms(x: np.ndarray) -> float:
    """Root-mean-square level of a signal."""
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def mix(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale `noise` so the speech-to-noise power ratio equals `snr_db`, then add it to `speech`."""
    assert len(speech) == len(noise), "speech and noise must have the same length"
    return speech + noise * rms(speech) / (rms(noise) * 10 ** (snr_db / 20))


def _english_speech() -> set:
    """Names of MUSAN speech files with English talkers: all of us-gov + librivox marked english."""
    names = {p.stem for p in (MUSAN_DIR / "speech" / "us-gov").glob("*.wav")}
    for line in open(MUSAN_DIR / "speech" / "librivox" / "ANNOTATIONS"):
        parts = line.split()
        if len(parts) >= 3 and parts[2] == "english":
            names.add(parts[0])
    return names


def noise_files(kind: str, split: str = "test") -> list:
    """Files of one noise source ("noise" / "music" / "babble" / "babble_en") in the
    "test", "train" or "dev" pool."""
    assert split in ("test", "train", "dev"), f"unknown split {split!r}"
    if (kind, split) not in _pools:
        if kind == "babble_en":                           # English subset of the babble pools
            english = _english_speech()
            for s in ("test", "train", "dev"):
                _pools[("babble_en", s)] = [f for f in noise_files("babble", s) if f.stem in english]
        else:
            files = sorted((MUSAN_DIR / _SOURCE_DIRS[kind]).rglob("*.wav"))
            order = np.random.default_rng(SEED).permutation(len(files))
            n_test = int(len(files) * TEST_FRACTION)
            rest = order[n_test:]                         # non-test half, in the same fixed order
            n_dev = int(len(rest) * DEV_FRACTION)
            _pools[(kind, "test")] = [files[i] for i in order[:n_test]]   # unchanged by the dev split
            _pools[(kind, "train")] = [files[i] for i in rest[:len(rest) - n_dev]]
            _pools[(kind, "dev")] = [files[i] for i in rest[len(rest) - n_dev:]]
    return _pools[(kind, split)]


def _crop(path: Path, length: int, rng):
    """Random crop of `length` samples from a file; loops the file if it is too short."""
    info = sf.info(path)
    if info.samplerate != SR or info.channels != 1:
        raise ValueError(f"{path}: {info.samplerate} Hz, {info.channels} ch (expected {SR} Hz mono)")
    n = info.frames
    if n >= length:
        start = int(rng.integers(0, n - length + 1))
        x, _ = sf.read(path, start=start, frames=length, dtype="float32")
    else:
        start = 0
        x, _ = sf.read(path, dtype="float32")
        x = np.tile(x, length // n + 1)[:length]
    return x, start


def get_noise(kind: str, length: int, segment_id: str, split: str = "test"):
    """Return (noise signal of `length` samples, info dict) for one utterance.

    info = {"noise_files": "a.wav;b.wav", "noise_offsets": "123;456"}, saved in the manifest.
    """
    rng = np.random.default_rng([SEED, zlib.crc32(f"{segment_id}|{kind}".encode())])
    if kind == "white":                                   # generated, no files to pick
        noise = rng.standard_normal(length).astype(np.float32)
        return noise, {"noise_files": "white", "noise_offsets": "0"}

    pool = noise_files(kind, split)
    n_parts = N_BABBLE if kind.startswith("babble") else 1

    for _ in range(20):                                   # retry if a crop is near-silent
        picks = rng.choice(len(pool), n_parts, replace=False)
        parts, offsets = [], []
        for p in picks:
            x, start = _crop(pool[p], length, rng)
            parts.append(x)
            offsets.append(start)
        if min(rms(x) for x in parts) > MIN_RMS:
            break
    noise = sum(x / rms(x) for x in parts).astype(np.float32)   # equal loudness per part
    info = {"noise_files": ";".join(str(pool[p].relative_to(MUSAN_DIR)) for p in picks),
            "noise_offsets": ";".join(map(str, offsets))}
    return noise, info
