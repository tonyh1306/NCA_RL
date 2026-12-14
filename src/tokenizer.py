"""Character-level tokenizer for Stages 2 to 4 (stories and arithmetic).

Every character is its own token, so every digit is its own token.
BPE tokenizers split numbers inconsistently ("1234" might become "12" + "34"),
which would add noise to an arithmetic experiment.

The vocabulary is fixed in code rather than built from the data, so every
run and every condition uses exactly the same token ids.
"""

from __future__ import annotations

import string
import unicodedata

import numpy as np

# Special tokens come first so their ids never change.
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]

# Printable ASCII without tabs and other odd whitespace, plus newline.
CHARS = list(string.ascii_letters + string.digits + string.punctuation + " \n")

VOCAB = SPECIALS + CHARS
STOI = {ch: i for i, ch in enumerate(VOCAB)}
ITOS = {i: ch for ch, i in STOI.items()}

PAD_ID, BOS_ID, EOS_ID, UNK_ID = (STOI[t] for t in SPECIALS)
VOCAB_SIZE = len(VOCAB)              # 100, so ids fit in uint8

# TinyStories contains some typographic characters. Map them to plain ASCII
# so they don't all become <unk>.
_REPLACEMENTS = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", "…": "...", " ": " ",
}


def normalize(text: str) -> str:
    """Replace typographic characters and strip accents where possible."""
    for src, dst in _REPLACEMENTS.items():
        text = text.replace(src, dst)
    # "café" -> "cafe": split letters from their accents, then drop the accents.
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def encode(text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
    ids = [STOI.get(ch, UNK_ID) for ch in normalize(text)]
    if add_bos:
        ids = [BOS_ID] + ids
    if add_eos:
        ids = ids + [EOS_ID]
    return ids


def decode(ids, skip_special: bool = True) -> str:
    out = []
    for i in ids:
        tok = ITOS.get(int(i), UNK)
        if skip_special and tok in SPECIALS:
            continue
        out.append(tok)
    return "".join(out)


def encode_documents(docs, dtype=np.uint8) -> np.ndarray:
    """Encode many documents into one flat array, each wrapped in BOS ... EOS.

    This is the format the pretraining loop reads: one long stream of ids,
    from which it cuts random windows of the context length.
    """
    chunks = [np.asarray(encode(d, add_bos=True, add_eos=True), dtype=dtype) for d in docs]
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=dtype)


def hf_tokenizer():
    """The same tokenizer as a Hugging Face tokenizer, for transformers and TRL."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel(STOI, unk_token=UNK))
    backend.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")  # one char each
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token=PAD, bos_token=BOS, eos_token=EOS, unk_token=UNK,
        padding_side="left",                      # required for batched generation
        clean_up_tokenization_spaces=False,
    )
