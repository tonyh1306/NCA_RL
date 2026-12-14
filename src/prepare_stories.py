"""Download TinyStories and save it as token ids.

    python src/prepare_stories.py
"""

import argparse
import urllib.request
from pathlib import Path

import numpy as np

import tokenizer

BASE_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
FILES = {"train": "TinyStories-train.txt", "val": "TinyStories-valid.txt"}
STORY_SEPARATOR = "<|endoftext|>"

# A lookup table from ASCII byte to token id. Using it is far faster than
# calling tokenizer.encode on 2 billion characters one at a time.
ASCII_TO_TOKEN = bytes(tokenizer.STOI.get(chr(i), tokenizer.UNK_ID) for i in range(256))


def download_if_missing(filename: str, folder: Path) -> Path:
    path = folder / filename
    if not path.exists():
        print(f"Downloading {filename}...")
        partial_path = path.with_suffix(".part")
        urllib.request.urlretrieve(BASE_URL + filename, partial_path)
        partial_path.replace(path)
    return path


def read_stories(path: Path):
    """Yield one story at a time, so the whole file is never held in memory."""
    lines = []
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            if line.strip() != STORY_SEPARATOR:
                lines.append(line)
                continue
            story = "".join(lines).strip()
            if story:
                yield story
            lines = []
    last_story = "".join(lines).strip()
    if last_story:
        yield last_story


def encode_story(story: str) -> bytes:
    """Token ids for one story, one byte each, wrapped in <bos> and <eos>."""
    # Normalizing is slow, and plain ASCII stories (almost all) don't need it.
    if not story.isascii():
        story = tokenizer.normalize(story)

    if story.isascii():
        body = story.encode("ascii").translate(ASCII_TO_TOKEN)
    else:
        body = bytes(tokenizer.encode(story))
    return bytes([tokenizer.BOS_ID]) + body + bytes([tokenizer.EOS_ID])


def encode_file(text_path: Path, output_path: Path):
    """Returns (number of stories, number of tokens)."""
    n_stories = 0
    n_tokens = 0
    # Write to a temporary file so an interrupted run leaves no half-finished output.
    partial_path = output_path.with_suffix(".tmp")
    with open(partial_path, "wb") as output:
        for story in read_stories(text_path):
            token_ids = encode_story(story)
            output.write(token_ids)
            n_stories += 1
            n_tokens += len(token_ids)
    partial_path.replace(output_path)
    return n_stories, n_tokens


def main():
    parser = argparse.ArgumentParser(description="Download and tokenize TinyStories.")
    parser.add_argument("--out", type=Path, default=Path("data/tinystories"))
    args = parser.parse_args()

    raw_folder = args.out / "raw"
    raw_folder.mkdir(parents=True, exist_ok=True)

    for split, filename in FILES.items():
        text_path = download_if_missing(filename, raw_folder)
        output_path = args.out / f"{split}.bin"
        n_stories, n_tokens = encode_file(text_path, output_path)
        print(f"{split}: {n_stories:,} stories, {n_tokens:,} tokens")


if __name__ == "__main__":
    main()
