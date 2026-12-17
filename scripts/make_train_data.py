"""
make_train_data.py — download GigaSpeech XS (training) and a 200-utterance dev subset.

Same method as make_subset.py: read the metadata CSVs, filter, then stream each
tar.gz once from Hugging Face and keep only the wanted wav files. Uses your own
Hugging Face login (huggingface-cli login); no token is stored in this file.

Filters (same as the test subset):
    - drop tag-only segments (<SIL>, <NOISE>, <MUSIC>, <OTHER>)
    - keep 1-20 s

Output:
    configs/giga_xs.csv           all filtered XS segments (training data, ~10 h)
    configs/giga_dev_subset.csv   200 dev segments (100 podcast / 100 youtube, seed 42)
    data/giga_xs/<sid>.wav        16 kHz mono wav
    data/giga_dev/<sid>.wav

Columns of both CSVs: segment_id, aid, source, duration, text

Usage (from the project root; safe to re-run: done files are skipped):
    .venv/bin/python scripts/make_train_data.py               # XS + dev, ~2.2 GB
    .venv/bin/python scripts/make_train_data.py --splits s    # S additional chunks, ~23 GB -> data/giga_s/, configs/giga_s.csv
"""
import tarfile
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import get_token, hf_hub_download, hf_hub_url

REPO = "speechcolab/gigaspeech"
SEED = 42
N_DEV_PER_SOURCE = 100
MIN_DUR, MAX_DUR = 1.0, 20.0
GARBAGE = {"<SIL>", "<NOISE>", "<MUSIC>", "<OTHER>"}

SPLITS = {
    # name: (metadata path, tar path, manifest, audio dir, n per source or None = keep all)
    "xs": ("data/metadata/xs_metadata/xs_chunks_0000_metadata.csv",
           "data/audio/xs_files/xs_chunks_0000.tar.gz",
           Path("configs/giga_xs.csv"), Path("data/giga_xs"), None),
    "dev": ("data/metadata/dev_metadata/dev_chunks_0000_metadata.csv",
            "data/audio/dev_files/dev_chunks_0000.tar.gz",
            Path("configs/giga_dev_subset.csv"), Path("data/giga_dev"), N_DEV_PER_SOURCE),
}


def select(meta_path, n_per_source):
    """Read one metadata CSV, apply the filters, optionally sample n per source."""
    df = pd.read_csv(hf_hub_download(REPO, meta_path, repo_type="dataset"))
    df["duration"] = df.end_time - df.begin_time
    n0 = len(df)
    df = df[~df.text_tn.str.split().apply(lambda w: set(w) <= GARBAGE)]
    df = df[df.duration.between(MIN_DUR, MAX_DUR)]
    if n_per_source:
        df = df.groupby("source", group_keys=False).sample(n=n_per_source, random_state=SEED)
    print(f"  {n0} segments -> {len(df)} kept, {df.duration.sum() / 3600:.2f} h, "
          f"{df.aid.nunique()} episodes")
    return df.sort_values("sid")


def extract(tar_path, want, audio_dir):
    """Stream one tar.gz and save the wanted <sid>.wav files into audio_dir."""
    need = {s for s in want if not (audio_dir / f"{s}.wav").exists()}
    if not need:
        print("  audio already extracted, skipping download")
        return
    print(f"  streaming {tar_path} to extract {len(need)} files ...")
    url = hf_hub_url(REPO, tar_path, repo_type="dataset")
    with requests.get(url, headers={"Authorization": f"Bearer {get_token()}"}, stream=True) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
            for m in tar:
                sid = Path(m.name).stem
                if sid in need:
                    (audio_dir / f"{sid}.wav").write_bytes(tar.extractfile(m).read())
                    need.discard(sid)
                    if len(need) % 1000 == 0:
                        print(f"    {len(need)} left", flush=True)
                    if not need:
                        break


def to_manifest(df):
    return df.rename(columns={"sid": "segment_id", "text_tn": "text"})[
        ["segment_id", "aid", "source", "duration", "text"]]


def run_simple(name):
    meta, tar_path, manifest, audio_dir, n = SPLITS[name]
    print(f"[{name}]")
    audio_dir.mkdir(parents=True, exist_ok=True)
    df = select(meta, n)
    to_manifest(df).to_csv(manifest, index=False)
    extract(tar_path, set(df.sid), audio_dir)
    saved = {p.stem for p in audio_dir.glob("*.wav")}
    print(f"  saved {len(set(df.sid) & saved)} / {len(df)} wav files -> {audio_dir}, manifest {manifest}")


def run_s():
    """GigaSpeech S = XS + 23 'additional' chunks (~240 h). Only the additional chunks are
    downloaded here (into data/giga_s/); configs/giga_s.csv lists XS + additional, with an
    'audio_dir' column telling where each wav is."""
    audio_dir, manifest = Path("data/giga_s"), Path("configs/giga_s.csv")
    audio_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for k in range(N_S_CHUNKS):
        print(f"[s chunk {k:04d} / {N_S_CHUNKS - 1:04d}]")
        df = select(f"data/metadata/s_metadata_additional/s_chunks_{k:04d}_metadata.csv", None)
        extract(f"data/audio/s_files_additional/s_chunks_{k:04d}.tar.gz", set(df.sid), audio_dir)
        parts.append(to_manifest(df).assign(audio_dir=str(audio_dir)))
    xs = pd.read_csv(SPLITS["xs"][2]).assign(audio_dir=str(SPLITS["xs"][3]))
    out = pd.concat([xs] + parts, ignore_index=True)
    out.to_csv(manifest, index=False)
    n_ok = sum((Path(d) / f"{s}.wav").exists() for s, d in zip(out.segment_id, out.audio_dir))
    print(f"S total: {len(out)} segments, {out.duration.sum() / 3600:.1f} h, {out.aid.nunique()} episodes, "
          f"{n_ok} wav files present -> {manifest}")


N_S_CHUNKS = 23

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["xs", "dev"], choices=["xs", "dev", "s"])
    for name in ap.parse_args().splits:
        run_s() if name == "s" else run_simple(name)
