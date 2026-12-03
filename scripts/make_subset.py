"""Build a fixed, stratified GigaSpeech test subset and save its audio locally.

Run from the project root:
    .venv/bin/python scripts/make_subset.py
"""
import tarfile
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import get_token, hf_hub_download, hf_hub_url

REPO = "speechcolab/gigaspeech"
SEED = 42
N_PER_SOURCE = 250                      # podcast 250 + youtube 250 = 500
MIN_DUR, MAX_DUR = 1.0, 20.0            # seconds
GARBAGE = {"<SIL>", "<NOISE>", "<MUSIC>", "<OTHER>"}

MANIFEST = Path("configs/giga_test_subset.csv")   # small, committed to git
AUDIO_DIR = Path("data/giga_test_subset")         # large, git-ignored
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# 1. Read metadata for the whole test split (3 small CSVs, ~7 MB)
dfs = []
for i in range(3):
    path = hf_hub_download(REPO, f"data/metadata/test_metadata/test_chunks_000{i}_metadata.csv",
                           repo_type="dataset")
    dfs.append(pd.read_csv(path).assign(chunk=i))
df = pd.concat(dfs, ignore_index=True)
df["duration"] = df.end_time - df.begin_time
print(f"test split: {len(df)} segments, {df.duration.sum()/3600:.1f} h")

# 2. Filter: drop tag-only (non-speech) segments, keep 1-20 s
df = df[~df.text_tn.str.split().apply(lambda w: set(w) <= GARBAGE)]
print(f"after removing non-speech: {len(df)}")
df = df[df.duration.between(MIN_DUR, MAX_DUR)]
print(f"after duration filter: {len(df)}")

# 3. Stratified sample by source, fixed seed; save manifest
sub = (df.groupby("source", group_keys=False)
         .sample(n=N_PER_SOURCE, random_state=SEED)
         .sort_values("sid"))
manifest = sub.rename(columns={"sid": "segment_id", "text_tn": "text"})[
    ["segment_id", "aid", "source", "duration", "chunk", "text"]]
manifest.to_csv(MANIFEST, index=False)
print(f"sampled {len(sub)} segments, {sub.duration.sum()/60:.1f} min "
      f"from {sub.aid.nunique()} episodes -> {MANIFEST}")
print(sub.source.value_counts().to_string())

# 4. Stream each tar.gz once and save only the selected wav files
want = set(sub.sid)
for i in sorted(sub.chunk.unique()):
    need = {s for s in sub[sub.chunk == i].sid if not (AUDIO_DIR / f"{s}.wav").exists()}
    if not need:
        print(f"chunk {i}: already done, skipping")
        continue
    print(f"chunk {i}: downloading to extract {len(need)} files ...")
    url = hf_hub_url(REPO, f"data/audio/test_files/test_chunks_000{i}.tar.gz", repo_type="dataset")
    with requests.get(url, headers={"Authorization": f"Bearer {get_token()}"}, stream=True) as r:
        r.raise_for_status()
        r.raw.decode_content = True
        with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
            for m in tar:
                sid = Path(m.name).stem
                if sid in need:
                    (AUDIO_DIR / f"{sid}.wav").write_bytes(tar.extractfile(m).read())
                    need.discard(sid)
                    if not need:          # got everything from this chunk, stop early
                        break
    print(f"chunk {i}: done")

# 5. Check
saved = {p.stem for p in AUDIO_DIR.glob("*.wav")}
missing = want - saved
print(f"saved {len(want & saved)} / {len(want)} wav files")
if missing:
    print("missing:", sorted(missing)[:10])