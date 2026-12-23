"""
train_4gram_giga.py — train a KenLM 4-gram on GigaSpeech XL training text.

The evaluation audio stays the 500-utterance GigaSpeech test subset built by
make_subset.py. This script never downloads train audio and never reads that
subset as language-model text. It only fetches the XL train metadata CSVs from
speechcolab/gigaspeech, the same Hugging Face repo and the same CSV layout
make_subset.py uses for the test split.

XL is the nested union of the GigaSpeech train subsets:
    xs                         1 metadata CSV
    s / m / l / xl additional  23 / 69 / 136 / 602 CSVs

Output (under git-ignored data/):
    data/giga_train_metadata/     cached train and test metadata CSVs
    data/lm/giga_xl_train.txt     cleaned lowercase training sentences
    data/lm/giga_xl_vocab.txt     unique training words, for pyctcdecode unigrams
    data/lm/giga_xl_4gram.arpa    KenLM 4-gram
    data/lm/giga_xl_4gram.binary  optional, written only if build_binary is on PATH

The GigaSpeech dev split is not used, so later alpha / beta tuning can stay on
dev. Training fails if any train segment id appears in the official test split
or in configs/giga_test_subset.csv.

KenLM training needs the lmplz program. The kenlm Python package only loads an
already-built ARPA file. If lmplz is missing from PATH, this script also looks
in tools/kenlm/bin/. If it is still missing, the script exits before download.

Usage (from the project root):
    .venv\\Scripts\\python.exe scripts\\train_4gram_giga.py
    .venv\\Scripts\\python.exe scripts\\train_4gram_giga.py --skip-train
    .venv\\Scripts\\python.exe scripts\\train_4gram_giga.py --memory 50%
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "speechcolab/gigaspeech"
TEST_MANIFEST = ROOT / "configs/giga_test_subset.csv"
META_DIR = ROOT / "data/giga_train_metadata"
LM_DIR = ROOT / "data/lm"
CORPUS = LM_DIR / "giga_xl_train.txt"
VOCAB = LM_DIR / "giga_xl_vocab.txt"
ARPA = LM_DIR / "giga_xl_4gram.arpa"
BINARY = LM_DIR / "giga_xl_4gram.binary"

# Nested XL train metadata. Counts match the Hugging Face GigaSpeech loader.
N_ARCHIVES = {"xs": 1, "s": 23, "m": 69, "l": 136, "xl": 602}
XL_PARTS = ("xs", "s", "m", "l", "xl")
N_TEST_CHUNKS = 3

GARBAGE = {"<SIL>", "<NOISE>", "<MUSIC>", "<OTHER>"}
PUNCT_TAGS = {"<COMMA>", "<PERIOD>", "<QUESTIONMARK>", "<EXCLAMATIONPOINT>"}
_TAG = re.compile(r"<[A-Z]+>")
_SPACE = re.compile(r"\s+")

LMPLZ_HELP = """
lmplz was not found on PATH, so the KenLM 4-gram cannot be trained.
The kenlm Python package can load an ARPA file, but it does not include lmplz.

Install the KenLM command-line tools, then put the folder that contains lmplz
(and optionally build_binary) on PATH, or place lmplz.exe in tools/kenlm/bin/.
KenLM is most reliable on Linux. On Windows you can compile KenLM or use a
prebuilt lmplz.exe.

Then rerun from the project root:
    .venv\\Scripts\\python.exe scripts\\train_4gram_giga.py
""".strip()


KENLM_BIN_DIRS = (
    ROOT / "tools" / "kenlm" / "bin",
    ROOT / "tools" / "kenlm",
)


def find_tool(name):
    """Return lmplz/build_binary from PATH or from the local tools/kenlm folder."""
    found = shutil.which(name) or shutil.which(f"{name}.exe")
    if found:
        return found
    for folder in KENLM_BIN_DIRS:
        for candidate in (folder / name, folder / f"{name}.exe"):
            if candidate.exists():
                return str(candidate)
    return None


def train_csv_relpath(subset, index):
    """Hugging Face path of one XL train metadata CSV. Audio is never requested."""
    folder = f"{subset}_metadata" if subset == "xs" else f"{subset}_metadata_additional"
    return f"data/metadata/{folder}/{subset}_chunks_{index:04d}_metadata.csv"


def cache_csv(relpath, dest):
    """Download one metadata CSV into dest, or reuse a non-empty cached copy."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    cached = hf_hub_download(REPO, relpath, repo_type="dataset")
    shutil.copy2(cached, dest)
    return dest


def clean_text(text_tn):
    """Lowercase one GigaSpeech transcript and drop tags. Empty / tag-only -> None."""
    if not isinstance(text_tn, str):
        return None
    words = text_tn.split()
    if not words or set(words) <= GARBAGE:
        return None
    kept = []
    for word in words:
        if word in GARBAGE or word in PUNCT_TAGS:
            continue
        kept.append(word)
    text = _TAG.sub(" ", " ".join(kept)).lower()
    text = _SPACE.sub(" ", text).strip()
    return text or None


def load_test_ids():
    """Segment ids from the 500-utt subset and from the full official test split."""
    if not TEST_MANIFEST.exists():
        raise SystemExit(f"missing {TEST_MANIFEST}; run scripts/make_subset.py first")
    subset_ids = set(pd.read_csv(TEST_MANIFEST)["segment_id"].astype(str))
    official_ids = set()
    for i in range(N_TEST_CHUNKS):
        rel = f"data/metadata/test_metadata/test_chunks_{i:04d}_metadata.csv"
        path = cache_csv(rel, META_DIR / "test" / Path(rel).name)
        official_ids.update(pd.read_csv(path, usecols=["sid"])["sid"].astype(str))
    print(f"test subset ids: {len(subset_ids)}")
    print(f"official test split ids: {len(official_ids)}")
    missing = subset_ids - official_ids
    if missing:
        raise SystemExit(
            "the 500-utt test subset has segment ids that are not in the official "
            f"test split, e.g. {sorted(missing)[:5]}"
        )
    return subset_ids, official_ids


def iter_train_csvs():
    """Yield (subset, index, local CSV path) for every XL train metadata file."""
    total = sum(N_ARCHIVES[s] for s in XL_PARTS)
    done = 0
    for subset in XL_PARTS:
        for i in range(N_ARCHIVES[subset]):
            rel = train_csv_relpath(subset, i)
            dest = META_DIR / subset / Path(rel).name
            done += 1
            existed = dest.exists() and dest.stat().st_size > 0
            path = cache_csv(rel, dest)
            status = "cached" if existed else "downloaded"
            print(f"[{done}/{total}] {status} {rel}")
            yield subset, i, path


def build_corpus(subset_ids, official_ids):
    """Write cleaned train text and vocab. Abort if any train sid is a test sid."""
    LM_DIR.mkdir(parents=True, exist_ok=True)
    vocab = set()
    n_rows = n_kept = n_dropped = 0
    hours = 0.0
    overlap_subset = []
    overlap_test = []

    with open(CORPUS, "w", encoding="utf-8", newline="\n") as out:
        for _, _, path in iter_train_csvs():
            df = pd.read_csv(path, usecols=["sid", "aid", "source", "begin_time", "end_time", "text_tn"])
            n_rows += len(df)
            hours += float((df.end_time - df.begin_time).clip(lower=0).sum()) / 3600
            for sid, text_tn in zip(df.sid.astype(str), df.text_tn):
                if sid in subset_ids:
                    overlap_subset.append(sid)
                if sid in official_ids:
                    overlap_test.append(sid)
                cleaned = clean_text(text_tn)
                if cleaned is None:
                    n_dropped += 1
                    continue
                out.write(cleaned + "\n")
                vocab.update(cleaned.split())
                n_kept += 1

    if overlap_subset:
        raise SystemExit(
            "train metadata overlaps the 500-utt test subset: "
            f"{len(overlap_subset)} ids, e.g. {overlap_subset[:5]}"
        )
    if overlap_test:
        raise SystemExit(
            "train metadata overlaps the official GigaSpeech test split: "
            f"{len(overlap_test)} ids, e.g. {overlap_test[:5]}"
        )

    with open(VOCAB, "w", encoding="utf-8", newline="\n") as out:
        for word in sorted(vocab):
            out.write(word + "\n")

    print(f"train rows: {n_rows} ({hours:.1f} h)")
    print(f"kept sentences: {n_kept}")
    print(f"dropped empty/tag-only: {n_dropped}")
    print(f"vocab size: {len(vocab)}")
    print(f"wrote {CORPUS}")
    print(f"wrote {VOCAB}")
    print("no overlap with the 500-utt test subset or the official test split")
    if n_kept == 0:
        raise SystemExit("cleaned corpus is empty")


def run_lmplz(lmplz, memory):
    """Estimate a 4-gram with modified Kneser-Ney and write the ARPA file."""
    print(f"training 4-gram with {lmplz} -o 4 -S {memory}")
    subprocess.run(
        [lmplz, "-o", "4", "-S", memory, "--text", str(CORPUS), "--arpa", str(ARPA)],
        check=True,
    )
    if not ARPA.exists() or ARPA.stat().st_size == 0:
        raise SystemExit(f"lmplz finished but {ARPA} is missing or empty")
    print(f"wrote {ARPA}")


def run_build_binary(build_binary):
    """Convert the ARPA file to KenLM binary format for faster later loading."""
    print(f"building binary LM with {build_binary}")
    subprocess.run([build_binary, str(ARPA), str(BINARY)], check=True)
    if not BINARY.exists() or BINARY.stat().st_size == 0:
        raise SystemExit(f"build_binary finished but {BINARY} is missing or empty")
    print(f"wrote {BINARY}")


def main():
    parser = argparse.ArgumentParser(description="Train a KenLM 4-gram on GigaSpeech XL text.")
    parser.add_argument("--skip-train", action="store_true",
                        help="download metadata and write the corpus/vocab only")
    parser.add_argument("--memory", default="50%",
                        help="lmplz -S memory budget (default: 50%%)")
    args = parser.parse_args()

    os.chdir(ROOT)

    lmplz = None
    if not args.skip_train:
        lmplz = find_tool("lmplz")
        if not lmplz:
            raise SystemExit(LMPLZ_HELP)

    print("GigaSpeech XL train metadata only; train audio is not downloaded")
    print("dev split is held out for later tuning")
    subset_ids, official_ids = load_test_ids()
    build_corpus(subset_ids, official_ids)

    if args.skip_train:
        print("skipping KenLM training (--skip-train)")
        return

    run_lmplz(lmplz, args.memory)
    build_binary = find_tool("build_binary")
    if build_binary:
        run_build_binary(build_binary)
    else:
        print("build_binary not on PATH; leaving the ARPA file uncompressed")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"KenLM command failed with exit code {exc.returncode}")
