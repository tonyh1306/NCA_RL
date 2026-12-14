"""Stage 0: NCA pre-pretraining data, its shuffled control, and the checks.

The trajectories come from the authors' own generator (src/nca_ref, unmodified),
called the way their scripts/prepretraining/nca_prepretraining.sh calls it:

    --grid 12 --patch 2 --num_colors 10 --seq_len 1024 --temperature 1e-4
    --dT 1 --init_rollout_steps 10 --train_num_rules 16000 --val_num_rules 2000
    --filter_rules --filter_rules_threshold 0.5 --filter_rules_upper_bound 1.0
    --filter_rules_mode gzip --generate_train

What that means in their code (src/nca_ppt.py):

  - Rules: 18,000 random NCA rules that pass the gzip filter (score in (0.5, 1.0)
    on 10 frames after a 10-step burn-in). The first 16,000 are for training,
    the last 2,000 for validation, so validation tests rules never trained on.
  - Training data comes in epochs of 16,000 trajectories, one per training rule,
    each epoch with fresh starting grids. Rules are sampled once and reused;
    they are not resampled per sequence.
  - Validation: 3,200 trajectories over the 2,000 validation rules.
  - Each trajectory: 10 burn-in steps dropped, then 27 frames. A frame is 36
    patch tokens wrapped in <grid> (10000) and </grid> (10001), so 38 tokens,
    1,026 per trajectory. Training reads tokens[:1025]: inputs [:1024],
    targets [1:1025].

Files written to --out:

    train.npy, val.npy                    uint16, shape (n, 1026)
    shuffled_train.npy, shuffled_val.npy  same tokens, structure destroyed
    rules.npy                             the 18,000 rule keys (JAX PRNG keys)
    meta.json, checks.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Settings from nca_prepretraining.sh 

GRID = 12
PATCH = 2
NUM_COLORS = 10
SEQ_LEN = 1024
TEMPERATURE = 1e-4
DT = 1
INIT_ROLLOUT_STEPS = 10
IDENTITY_BIAS = 0.0
FILTER_THRESHOLD = 0.5
FILTER_UPPER_BOUND = 1.0
FILTER_STEPS = 10                 # hard-coded n_steps=10 in nca_ppt.py
TRAIN_RULES = 16_000
VAL_RULES = 2_000
SIMS_PER_EPOCH = 500 * 16 * 2     # train_num_sim * batch_size * grad_accumulation_steps
VAL_SIMS = 100 * 16 * 2           # val_num_sim * batch_size * grad_accumulation_steps
MIN_GRID = 1                      # first frame is context only, not trained on

# Token layout

PATCH_TOKENS = NUM_COLORS ** (PATCH * PATCH)        # 10,000
GRID_START, GRID_END = PATCH_TOKENS, PATCH_TOKENS + 1
VOCAB_SIZE = PATCH_TOKENS + 2                       # 10,002
FRAME_LEN = (GRID // PATCH) ** 2 + 2                # 38
N_FRAMES = math.ceil(SEQ_LEN / FRAME_LEN)           # 27
STORED_LEN = N_FRAMES * FRAME_LEN                   # 1,026


def marker_positions() -> np.ndarray:
    """Positions of <grid> and </grid>. Identical in every sequence."""
    starts = np.arange(N_FRAMES) * FRAME_LEN
    return np.sort(np.concatenate([starts, starts + FRAME_LEN - 1]))


def patch_positions() -> np.ndarray:
    keep = np.ones(STORED_LEN, dtype=bool)
    keep[marker_positions()] = False
    return np.flatnonzero(keep)


# Generation (JAX, via the authors' code)
def _tokenizer():
    from nca_ref.tokenizers import NCA_Tokenizer
    return NCA_Tokenizer(PATCH, num_colors=NUM_COLORS)


def sample_rules(key, n_rules: int):
    """n_rules rule keys that pass the gzip filter, exactly as nca_ppt.py does."""
    from nca_ref.nca import generate_rules_batch
    return generate_rules_batch(
        seed=key, num_rules=n_rules, tokenizer=_tokenizer(),
        dT=DT, n_steps=FILTER_STEPS, threshold=FILTER_THRESHOLD,
        upper_bound=FILTER_UPPER_BOUND, mode="gzip", start_step=INIT_ROLLOUT_STEPS,
        grid=GRID, d_state=NUM_COLORS, identity_bias=IDENTITY_BIAS,
        temperature=TEMPERATURE,
    )


def _rollout_batch_fn():
    """The per-trajectory rollout from generate_nca_dataset, jitted and vmapped."""
    import jax
    from nca_ref.nca import NCA, rollout_simulation

    nca = NCA(grid_size=GRID, d_state=NUM_COLORS, n_groups=1,
              identity_bias=IDENTITY_BIAS, temperature=TEMPERATURE)

    def one(rng, rule_seed):
        params = nca.default_params(rule_seed)
        return rollout_simulation(
            rng, params, substrate=nca, rollout_steps=DT * N_FRAMES, k_steps=DT,
            time_sampling="video", start_step=INIT_ROLLOUT_STEPS,
        )

    return jax.jit(jax.vmap(one))


def _tile_rules(rules, num_sims: int):
    """How generate_nca_dataset assigns rules to trajectories when given rule_seeds."""
    import jax.numpy as jnp
    tiled = jnp.tile(rules, (num_sims // rules.shape[0], 1))
    return jnp.concatenate([tiled, rules[: num_sims - tiled.shape[0]]], axis=0)


def simulate(key, rules, num_sims: int, out: np.ndarray, chunk: int = 2048, rollout=None) -> None:
    """Fill out[:num_sims] with token sequences, as build_dataloader would make them.

    Same trajectory keys and rule assignment as generate_nca_dataset(key, num_sims,
    rule_seeds=rules), computed in chunks to bound memory.
    """
    import jax
    rollout = rollout or _rollout_batch_fn()
    tok = _tokenizer()
    sim_keys = jax.random.split(key, num_sims)
    rule_keys = _tile_rules(rules, num_sims)
    for start in range(0, num_sims, chunk):
        stop = min(start + chunk, num_sims)
        n = stop - start
        k, r = sim_keys[start:stop], rule_keys[start:stop]
        if n < chunk:                        # pad to a fixed shape: one compile only
            k = jax.numpy.concatenate([k, jax.numpy.repeat(k[-1:], chunk - n, 0)])
            r = jax.numpy.concatenate([r, jax.numpy.repeat(r[-1:], chunk - n, 0)])
        sims = rollout(k, r)[:n]             # (n, 27, 12, 12, 1)
        seq, _ = tok.encode_task(sims)
        out[start:stop] = seq.numpy().astype(np.uint16)


def generate(out_dir, total_tokens: int, seed: int = 0, train_rules: int = TRAIN_RULES,
             val_rules: int = VAL_RULES, sims_per_epoch: int = SIMS_PER_EPOCH,
             val_sims: int = VAL_SIMS, chunk: int = 2048) -> dict:
    """Write train.npy, val.npy and rules.npy. Returns the metadata."""
    import jax

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_train = math.ceil(total_tokens / SEQ_LEN)
    n_epochs = math.ceil(n_train / sims_per_epoch)

    # Same key handling as nca_ppt.main.
    base = jax.random.PRNGKey(seed)
    loader_rng = jax.random.split(base, 3)
    epoch_keys = jax.random.split(base, n_epochs)

    t0 = time.time()
    rules = sample_rules(loader_rng[1], train_rules + val_rules)
    train_r, val_r = rules[:train_rules], rules[train_rules:]
    np.save(out / "rules.npy", np.asarray(rules))
    print(f"{len(rules):,} rules passed the gzip filter ({time.time() - t0:.0f}s)")

    rollout = _rollout_batch_fn()
    train = np.lib.format.open_memmap(out / "train.npy", "w+", np.uint16, (n_train, STORED_LEN))
    for e in range(n_epochs):
        start = e * sims_per_epoch
        n = min(sims_per_epoch, n_train - start)
        buf = np.empty((sims_per_epoch, STORED_LEN), np.uint16)
        simulate(epoch_keys[e], train_r, sims_per_epoch, buf, chunk, rollout)
        train[start:start + n] = buf[:n]
        print(f"epoch {e + 1}/{n_epochs}: {start + n:,}/{n_train:,} sequences ({time.time() - t0:.0f}s)")
    train.flush()

    val = np.empty((val_sims, STORED_LEN), np.uint16)
    simulate(loader_rng[1], val_r, val_sims, val, chunk, rollout)   # nca_ppt.py reuses loader_rng[1] here
    np.save(out / "val.npy", val)

    meta = dict(seed=seed, total_tokens=total_tokens, train_sequences=n_train,
                val_sequences=val_sims, epochs=n_epochs, train_rules=train_rules,
                val_rules=val_rules, vocab_size=VOCAB_SIZE, stored_len=STORED_LEN,
                seq_len=SEQ_LEN, frame_len=FRAME_LEN, temperature=TEMPERATURE,
                init_rollout_steps=INIT_ROLLOUT_STEPS, filter_threshold=FILTER_THRESHOLD)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta

def shuffle_sequences(seqs: np.ndarray, seed: int, out: np.ndarray | None = None,
                      chunk: int = 10_000) -> np.ndarray:
    """Permute the patch tokens within each sequence, across all frames.

    <grid> and </grid> stay where they were, so vocabulary, token counts,
    length and format are unchanged; spatial and temporal structure are gone.
    """
    rng = np.random.default_rng(seed)
    pos = patch_positions()
    out = np.empty_like(seqs) if out is None else out
    for s in range(0, len(seqs), chunk):
        block = np.array(seqs[s:s + chunk])
        block[:, pos] = rng.permuted(block[:, pos], axis=1)
        out[s:s + chunk] = block
    return out


def write_shuffled(out_dir, seed: int = 0) -> None:
    out = Path(out_dir)
    for i, split in enumerate(["train", "val"]):
        src = np.load(out / f"{split}.npy", mmap_mode="r")
        dst = np.lib.format.open_memmap(out / f"shuffled_{split}.npy", "w+", np.uint16, src.shape)
        shuffle_sequences(src, seed + 1000 + i, dst)
        dst.flush()

def token_counts(seqs: np.ndarray, chunk: int = 10_000) -> np.ndarray:
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    for s in range(0, len(seqs), chunk):
        counts += np.bincount(np.asarray(seqs[s:s + chunk]).ravel(), minlength=VOCAB_SIZE)
    return counts


def unigram_entropy(seqs: np.ndarray) -> float:
    """Entropy in nats of the token distribution: the loss a model plateaus at
    if it learns only token frequencies (check 3 compares the shuffled model's
    final loss to this)."""
    c = token_counts(seqs).astype(np.float64)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log(p)).sum())


def decode_frames(seq: np.ndarray) -> np.ndarray:
    """One sequence -> (27, 12, 12) grid of cell states."""
    tok = _tokenizer()
    patches = np.asarray(seq).reshape(N_FRAMES, FRAME_LEN)[:, 1:-1].astype(np.int64)
    return np.asarray(tok.decode_task(patches.reshape(1, -1), dims=(GRID, GRID)))[0]


def _neighborhood_counts(seq: np.ndarray) -> tuple[int, int, int]:
    """(agreeing, repeated, all) cell transitions in one sequence.

    Group cells by their wrapped 3x3 neighborhood. For neighborhoods seen at
    least twice ("repeated"), count transitions whose next state matches the
    most common next state for that neighborhood ("agreeing").
    """
    g = decode_frames(seq)
    prev, nxt = g[:-1], g[1:]
    key = np.zeros(prev.shape, dtype=np.int64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            key = key * NUM_COLORS + np.roll(prev, (dy, dx), axis=(1, 2))
    combo = np.sort((key * NUM_COLORS + nxt).ravel())
    uniq, counts = np.unique(combo, return_counts=True)
    keys = uniq // NUM_COLORS
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    per_key_total = np.add.reduceat(counts, starts)
    per_key_max = np.maximum.reduceat(counts, starts)
    repeated = per_key_total >= 2
    return int(per_key_max[repeated].sum()), int(per_key_total[repeated].sum()), int(nxt.size)


def sequence_consistency(seq: np.ndarray) -> tuple[float, float]:
    """(consistency, coverage) for one sequence.

    consistency: share of repeated-neighborhood transitions that agree.
    coverage: share of all transitions whose neighborhood repeats, i.e. how
    much data the consistency is measured on.
    """
    agree, repeated, total = _neighborhood_counts(seq)
    return (agree / repeated if repeated else float("nan")), repeated / total


def rule_consistency(seqs: np.ndarray, max_seqs: int = 200) -> float:
    """Consistency pooled over sequences. Near 1.0 for real NCA data, much
    lower once shuffled."""
    agree = repeated = 0
    for seq in seqs[:max_seqs]:
        a, r, _ = _neighborhood_counts(seq)
        agree, repeated = agree + a, repeated + r
    return float(agree / repeated) if repeated else float("nan")


def gzip_score(seq: np.ndarray) -> float:
    """The authors' complexity score for one stored sequence: gzip ratio of the
    patch tokens of the first FILTER_STEPS frames, markers removed, as int32.

    Stored sequences already skip the burn-in, so these are the same frames
    the rule filter scored (on a different starting grid).
    """
    from nca_ref.nca import gzip_complexity
    frames = np.asarray(seq).reshape(N_FRAMES, FRAME_LEN)[:FILTER_STEPS, 1:-1]
    return float(gzip_complexity(frames.astype(np.int32).tobytes()))


def run_checks(out_dir, max_seqs: int = 200) -> dict:
    out = Path(out_dir)
    orig = np.load(out / "train.npy", mmap_mode="r")
    shuf = np.load(out / "shuffled_train.npy", mmap_mode="r")
    marks = marker_positions()
    checks = {
        "1_token_counts_identical": bool(np.array_equal(token_counts(orig), token_counts(shuf))),
        "markers_in_place": bool(np.array_equal(np.asarray(orig[:1000, marks]), np.asarray(shuf[:1000, marks]))),
        "2_consistency_original": rule_consistency(orig, max_seqs),
        "2_consistency_shuffled": rule_consistency(shuf, max_seqs),
        "3_unigram_entropy_nats": unigram_entropy(orig),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    return checks


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Generate NCA data, its shuffled copy, and the checks.")
    p.add_argument("--out", default="data/nca")
    p.add_argument("--tokens", type=int, default=150_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=2048, help="trajectories per JAX batch")
    p.add_argument("--checks-only", action="store_true")
    a = p.parse_args()

    if not a.checks_only:
        meta = generate(a.out, a.tokens, a.seed, chunk=a.chunk)
        print(json.dumps(meta, indent=2))
        write_shuffled(a.out, a.seed)
    print(json.dumps(run_checks(a.out), indent=2))
