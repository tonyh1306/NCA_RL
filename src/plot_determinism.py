"""The slide figure: does shuffling NCA data destroy its rule structure?

    cd src && python plot_determinism.py

Steps:
  1. Generate NCA trajectories and keep the complex ones (gzip score > 0.5).
  2. Make the shuffled control: same tokens, order scrambled, markers fixed.
  3. For both, measure local determinism: when a 3x3 neighborhood repeats,
     how often is it followed by the same next state?
  4. Plot the two distributions, and report gzip for comparison.

Expected: original data near 1.0 (a real rule), shuffled data well below,
while gzip barely changes. That shows the shuffled control removes the
structure the hypothesis is about.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import nca_data as nd

GREEN, RED = "#55A868", "#C44E52"


def measure(seqs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sequence consistency, coverage and gzip score."""
    det = np.array([nd.sequence_consistency(s) for s in seqs])      # (N, 2)
    gz = np.array([nd.gzip_score(s) for s in seqs])                 # (N,)
    return det[:, 0], det[:, 1], gz


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=400, help="trajectories to keep")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="../figures/nca/nca_determinism.png")
    args = p.parse_args()

    import jax

    # 1. Original data: complex rules only (the authors' gzip filter), one
    #    trajectory per rule. Token sequences of shape (N, 1026).
    rule_key, sim_key = jax.random.split(jax.random.PRNGKey(args.seed))
    rules = nd.sample_rules(rule_key, args.n)
    original = np.empty((args.n, nd.STORED_LEN), np.uint16)
    nd.simulate(sim_key, rules, args.n, original, chunk=min(args.n, 512))

    # 2. Shuffled control: same tokens, order scrambled, markers fixed.
    shuffled = nd.shuffle_sequences(original, seed=args.seed + 1000)

    # 3. Measure both.
    cons_o, cov_o, gz_o = measure(original)
    cons_s, cov_s, gz_s = measure(shuffled)

    # 4. Plot.
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    bins = np.linspace(0, 1, 41)

    left.hist(cons_o, bins=bins, alpha=0.7, color=GREEN, label=f"original (mean {np.nanmean(cons_o):.2f})")
    left.hist(cons_s, bins=bins, alpha=0.7, color=RED, label=f"shuffled (mean {np.nanmean(cons_s):.2f})")
    left.set_xlabel("consistency: same 3x3 neighborhood -> same next state")
    left.set_ylabel("trajectories")
    left.set_title("Main structure check (higher = rule-like)", fontsize=10)
    left.legend(fontsize=8, loc="upper left")

    right.hist(cov_o, bins=bins, alpha=0.7, color=GREEN, label=f"original (mean {cov_o.mean():.2f})")
    right.hist(cov_s, bins=bins, alpha=0.7, color=RED, label=f"shuffled (mean {cov_s.mean():.2f})")
    right.set_xlabel("coverage: share of transitions with a repeated neighborhood")
    right.set_title("How much data the consistency is measured on", fontsize=10)
    right.legend(fontsize=8)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)

    # Numbers to quote. gzip is included to show it does NOT separate the two.
    print(f"{'':10s} {'consistency':>12s} {'coverage':>9s} {'gzip':>6s}")
    print(f"{'original':10s} {np.nanmean(cons_o):12.3f} {cov_o.mean():9.3f} {np.median(gz_o):6.3f}")
    print(f"{'shuffled':10s} {np.nanmean(cons_s):12.3f} {cov_s.mean():9.3f} {np.median(gz_s):6.3f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
