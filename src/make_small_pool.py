"""NCA data from a small pool of rules, each reused many times.

    python src/make_small_pool.py --rules 100

Writes data/nca_pool100/nca/{train,val,shuffled_train,shuffled_val}.npy.
  train / val        trajectories of the SAME pool rules (new random starts)
  shuffled_*         the same sequences with patch tokens permuted within each sequence
The existing data/nca/val.npy (2,000 rules never used for training) is the
held-out set: it tells whether the model learned the pool's rules or learned to infer rules.
"""
import argparse
from pathlib import Path

import jax
import numpy as np

import nca_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules", type=int, default=100)
    parser.add_argument("--sims-per-rule", type=int, default=1000)
    parser.add_argument("--val-sims", type=int, default=1000)
    parser.add_argument("--source", type=Path, default=Path("data/nca"))
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    out = Path(f"data/nca_pool{args.rules}") / "nca"
    out.mkdir(parents=True, exist_ok=True)
    pool = jax.numpy.asarray(np.load(args.source / "rules.npy")[:args.rules])   # first rules = training rules
    keys = jax.random.split(jax.random.PRNGKey(args.seed), 2)
    rollout = nca_data._rollout_batch_fn()

    for name, key, n in [("train", keys[0], args.rules * args.sims_per_rule), ("val", keys[1], args.val_sims)]:
        seqs = np.empty((n, nca_data.STORED_LEN), np.uint16)
        nca_data.simulate(key, pool, n, seqs, rollout=rollout)
        np.save(out / f"{name}.npy", seqs)
        np.save(out / f"shuffled_{name}.npy", nca_data.shuffle_sequences(seqs, args.seed + len(name)))
        print(name, seqs.shape)


if __name__ == "__main__":
    main()
