import re, json
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
from huggingface_hub import hf_hub_download

_spelling = json.load(open(hf_hub_download("openai/whisper-small", "normalizer.json")))
_norm = EnglishTextNormalizer(_spelling)

_TAG = re.compile(r"<[A-Z]+>")
_GARBAGE = {"<SIL>", "<NOISE>", "<MUSIC>", "<OTHER>"}

def is_garbage(ref: str) -> bool:
    return set(ref.split()) <= _GARBAGE

def normalize_ref(ref: str) -> str:
    return _norm(_TAG.sub(" ", ref))

def normalize_hyp(hyp: str) -> str:
    return _norm(hyp)