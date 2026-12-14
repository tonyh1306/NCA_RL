"""Checks for Step 1. Run with:  python -m pytest tests -q"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import arithmetic as ar
import tokenizer as tok


# --- arithmetic -------------------------------------------------------------

def test_example_from_proposal():
    expected = "3+6=9 c0 | 1+7=8 c0 | 2+9=11 c1 | 8+3+1=12 c1 | 4+0+1=5 c0"
    assert ar.worked_steps(48213, 3976) == expected
    assert ar.full_text(48213, 3976).endswith("A: 52189\n")


def test_steps_reconstruct_the_sum():
    """Rebuild the answer from the S line alone, for many random problems."""
    rng = random.Random(1)
    for _ in range(5_000):
        a = ar.random_operand(rng, 1, 7)
        b = ar.random_operand(rng, 1, 7)
        digits, carry = [], 0
        for step in ar.worked_steps(a, b).split(" | "):
            eq, c = step.split(" ")
            total = int(eq.split("=")[1])
            digits.append(total % 10)
            carry = int(c[1])
        if carry:
            digits.append(1)
        assert int("".join(map(str, reversed(digits)))) == a + b


def test_final_carry_adds_a_digit():
    assert ar.worked_steps(999, 1).endswith("c1")
    assert ar.full_text(999, 1).endswith("A: 1000\n")


def test_reward_and_parser():
    assert ar.reward(2, 3, "S: 2+3=5 c0\nA: 5\n") == 1.0
    assert ar.reward(2, 3, "S: 2+3=5 c0\nA: 6\n") == 0.0
    assert ar.reward(2, 3, "no answer line") == 0.0
    assert ar.reward(2, 3, "A: five") == 0.0
    assert ar.parse_answer("A:  42 \n") == 42


def test_splits_are_disjoint_and_in_range():
    sizes = {
        "test_in":   dict(n=500,    min_digits=3, max_digits=5),
        "test_long": dict(n=500,    min_digits=6, max_digits=7),
        "val":       dict(n=500,    min_digits=3, max_digits=5),
        "rl_train":  dict(n=5_000,  min_digits=3, max_digits=5),
        "pretrain":  dict(n=20_000, min_digits=1, max_digits=5),
    }
    splits = ar.make_splits(seed=0, sizes=sizes)
    seen = {}
    for name, problems in splits.items():
        assert len(problems) == sizes[name]["n"]
        lo, hi = sizes[name]["min_digits"], sizes[name]["max_digits"]
        for a, b in problems:
            assert lo <= len(str(a)) <= hi and lo <= len(str(b)) <= hi
            key = ar.pair_key(a, b)
            assert key not in seen, f"{key} is in both {seen.get(key)} and {name}"
            seen[key] = name


def test_same_seed_same_splits():
    sizes = {"val": dict(n=100, min_digits=3, max_digits=5)}
    assert ar.make_splits(7, sizes) == ar.make_splits(7, sizes)


# --- tokenizer --------------------------------------------------------------

def test_vocab_fits_uint8():
    assert tok.VOCAB_SIZE <= 256


def test_roundtrip_arithmetic():
    text = ar.full_text(48213, 3976)
    assert tok.decode(tok.encode(text)) == text


def test_every_digit_is_one_token():
    assert len(tok.encode("1234567890")) == 10


def test_typographic_characters_normalized():
    assert tok.decode(tok.encode("“Hi,” she said… café")) == '"Hi," she said... cafe'


def test_encode_documents_wraps_each_doc():
    arr = tok.encode_documents(["ab", "c"])
    assert list(arr) == [tok.BOS_ID, tok.STOI["a"], tok.STOI["b"], tok.EOS_ID,
                         tok.BOS_ID, tok.STOI["c"], tok.EOS_ID]
