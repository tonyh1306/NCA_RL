"""Addition problems with worked steps, and the disjoint data splits.

Every problem is written in three lines:

    Q: 48213+3976=
    S: 3+6=9 c0 | 1+7=8 c0 | 2+9=11 c1 | 8+3+1=12 c1 | 4+0+1=5 c0
    A: 52189

Q is the prompt. S is the worked solution: one step per digit column,
right to left, with the carry going out of that column (c0 or c1).
A is the final answer. During RL the model sees only the Q line and
must write S and A itself; the reward checks only A.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

def worked_steps(a: int, b: int) -> str:
    """Column-by-column addition, right to left, as one line of text."""
    da, db = str(a)[::-1], str(b)[::-1]          # digits, least significant first
    steps, carry = [], 0
    for i in range(max(len(da), len(db))):
        x = int(da[i]) if i < len(da) else 0       # missing digits count as 0
        y = int(db[i]) if i < len(db) else 0
        total = x + y + carry
        lhs = f"{x}+{y}+1" if carry else f"{x}+{y}"
        carry = total // 10
        steps.append(f"{lhs}={total} c{carry}")
    return " | ".join(steps)


def prompt(a: int, b: int) -> str:
    """The Q line only. This is what the model sees during RL."""
    return f"Q: {a}+{b}=\n"


def full_text(a: int, b: int) -> str:
    """Q, S and A lines. Used for language pretraining (Stage 2)."""
    return f"{prompt(a, b)}S: {worked_steps(a, b)}\nA: {a + b}\n"


def parse_answer(completion: str) -> int | None:
    """Read the number on the A: line of a model's output.

    Returns None for anything malformed, which the reward treats as wrong.
    """
    for line in completion.splitlines():
        if line.startswith("A:"):
            value = line[2:].strip()
            return int(value) if value.isdigit() else None
    return None


def reward(a: int, b: int, completion: str) -> float:
    """1.0 if the A: line is the correct sum, else 0.0."""
    return 1.0 if parse_answer(completion) == a + b else 0.0

def random_operand(rng: random.Random, min_digits: int, max_digits: int) -> int:
    """A number whose digit count is uniform in [min_digits, max_digits]."""
    n = rng.randint(min_digits, max_digits)
    low = 0 if n == 1 else 10 ** (n - 1)     
    return rng.randint(low, 10 ** n - 1)


def pair_key(a: int, b: int) -> tuple[int, int]:
    """a+b and b+a count as the same problem when checking for overlap."""
    return (a, b) if a <= b else (b, a)


def sample_set(
    rng: random.Random,
    n: int,
    min_digits: int,
    max_digits: int,
    exclude: set[tuple[int, int]],
) -> list[tuple[int, int]]:
    """n unique problems, none of which appear in `exclude`.

    Adds the chosen problems to `exclude`, so later sets can't reuse them.
    """
    chosen: list[tuple[int, int]] = []
    attempts = 0
    while len(chosen) < n:
        attempts += 1
        if attempts > 50 * n + 1000:
            raise RuntimeError(
                f"Could not find {n} unique problems with {min_digits}-{max_digits} digits"
            )
        a = random_operand(rng, min_digits, max_digits)
        b = random_operand(rng, min_digits, max_digits)
        key = pair_key(a, b)
        if key in exclude:
            continue
        exclude.add(key)
        chosen.append((a, b))
    return chosen

SPLITS = {
    "test_in":   dict(n=1_000,     min_digits=3, max_digits=5),  # unseen, same lengths as RL
    "test_long": dict(n=1_000,     min_digits=6, max_digits=7),  # longer than any training problem
    "val":       dict(n=1_000,     min_digits=3, max_digits=5),  # for choosing checkpoints only
    "rl_train":  dict(n=100_000,   min_digits=3, max_digits=5),  # problems GRPO trains on
    "pretrain":  dict(n=1_000_000, min_digits=1, max_digits=5),  # mixed into Stage 2 with TinyStories
}


def make_splits(seed: int = 0, sizes: dict | None = None) -> dict[str, list[tuple[int, int]]]:
    """Generate every split with no shared problems between any two."""
    rng = random.Random(seed)
    used: set[tuple[int, int]] = set()
    spec = sizes or SPLITS
    return {name: sample_set(rng, exclude=used, **cfg) for name, cfg in spec.items()}


def save_splits(splits: dict[str, list[tuple[int, int]]], out_dir: str | Path) -> None:
    """One JSONL file per split: {"a": ..., "b": ..., "answer": ...} per line.

    The pretraining split is also written as plain text in full worked-step
    format, ready to be tokenized and mixed with TinyStories.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, problems in splits.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for a, b in problems:
                f.write(json.dumps({"a": a, "b": b, "answer": a + b}) + "\n")
    with open(out / "pretrain.txt", "w") as f:
        for a, b in splits["pretrain"]:
            f.write(full_text(a, b) + "\n")      # blank line between problems


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate the addition splits.")
    parser.add_argument("--out", default="data/arithmetic")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    splits = make_splits(args.seed)
    save_splits(splits, args.out)
    for name, problems in splits.items():
        print(f"{name:10s} {len(problems):>9,} problems")
    a, b = splits["test_in"][0]
    print("\nExample:\n" + full_text(a, b))
