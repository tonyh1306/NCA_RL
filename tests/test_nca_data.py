"""Checks for the NCA data (Stage 0). Run with:  python -m pytest tests -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import nca_data as nd

jax = pytest.importorskip("jax")


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    out = tmp_path_factory.mktemp("nca")
    nd.generate(out, total_tokens=60 * nd.SEQ_LEN, seed=0, train_rules=20,
                val_rules=5, sims_per_epoch=25, val_sims=8, chunk=16)
    nd.write_shuffled(out, seed=0)
    return out


def test_layout(small):
    t = np.load(small / "train.npy")
    assert t.shape == (60, nd.STORED_LEN) and t.dtype == np.uint16
    assert (t[:, nd.marker_positions()][:, ::2] == nd.GRID_START).all()
    assert (t[:, nd.marker_positions()][:, 1::2] == nd.GRID_END).all()
    assert t[:, nd.patch_positions()].max() < nd.PATCH_TOKENS


def test_matches_authors_generator():
    """Chunked simulate() gives the same tokens as their generate_nca_dataset."""
    from nca_ref.nca import generate_nca_dataset
    key = jax.random.PRNGKey(3)
    rules = nd.sample_rules(jax.random.PRNGKey(4), 6)
    sims = generate_nca_dataset(key, num_sims=10, grid=nd.GRID, d_state=nd.NUM_COLORS,
                                temperature=nd.TEMPERATURE, num_examples=nd.N_FRAMES,
                                num_rules=6, dT=nd.DT, start_step=nd.INIT_ROLLOUT_STEPS,
                                rule_seeds=rules)
    expected = nd._tokenizer().encode_task(sims)[0].numpy()
    got = np.empty((10, nd.STORED_LEN), np.uint16)
    nd.simulate(key, rules, 10, got, chunk=4)
    assert np.array_equal(got, expected)


def test_rules_pass_gzip_filter():
    from nca_ref.nca import compute_rule_gzip_batch
    rules = nd.sample_rules(jax.random.PRNGKey(5), 8)
    scores = compute_rule_gzip_batch(rules, nd._tokenizer(), n_steps=nd.FILTER_STEPS,
                                     temperature=nd.TEMPERATURE, dT=nd.DT,
                                     start_step=nd.INIT_ROLLOUT_STEPS, mode="gzip")
    assert (np.asarray(scores) > nd.FILTER_THRESHOLD).all()


def test_same_seed_same_data(tmp_path):
    for name in ("a", "b"):
        nd.generate(tmp_path / name, total_tokens=4 * nd.SEQ_LEN, seed=1, train_rules=4,
                    val_rules=2, sims_per_epoch=4, val_sims=2, chunk=4)
    assert np.array_equal(np.load(tmp_path / "a/train.npy"), np.load(tmp_path / "b/train.npy"))


def test_shuffle_checks(small):
    c = nd.run_checks(small, max_seqs=30)
    assert c["1_token_counts_identical"] and c["markers_in_place"]
    assert c["2_consistency_original"] > 0.98
    assert c["2_consistency_shuffled"] < 0.8


def test_val_rules_not_in_train(small):
    rules = np.load(small / "rules.npy")
    train, val = {tuple(r) for r in rules[:20]}, {tuple(r) for r in rules[20:]}
    assert not train & val
