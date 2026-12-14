"""Checks for the stories, model, pretraining, GRPO and evaluation code."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from trl.trainer.utils import add_fused_lm_head

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import arithmetic
import evaluate
import grpo
import nca_data
import prepare_stories
import pretrain
import tokenizer
from model import LeftPaddedGPT2, new_model, with_new_vocabulary


def tiny_model(vocab_size=tokenizer.VOCAB_SIZE):
    torch.manual_seed(0)
    return new_model(vocab_size, n_layers=2, n_heads=2, embed_dim=32, context_length=160)


def test_story_encoding_matches_tokenizer(tmp_path):
    stories = ["Tom ran.\n\nHe was happy.", "“Hi,” she said… café 🙂"]
    text_path = tmp_path / "stories.txt"
    text_path.write_text("\n<|endoftext|>\n".join(stories), encoding="utf-8")
    prepare_stories.encode_file(text_path, tmp_path / "stories.bin")
    encoded = np.fromfile(tmp_path / "stories.bin", np.uint8)
    assert np.array_equal(encoded, tokenizer.encode_documents(stories))


def test_hugging_face_tokenizer_gives_the_same_ids():
    hf = tokenizer.hf_tokenizer()
    text = arithmetic.full_text(48213, 3976) + "Tom ran! \"Why?\""
    assert hf(tokenizer.BOS + text)["input_ids"] == tokenizer.encode(text, add_bos=True)
    assert hf.decode(tokenizer.encode(text)) == text
    assert (hf.pad_token_id, hf.eos_token_id) == (tokenizer.PAD_ID, tokenizer.EOS_ID)


def test_new_vocabulary_keeps_all_other_weights():
    old = tiny_model(nca_data.VOCAB_SIZE)
    new = with_new_vocabulary(old, tokenizer.VOCAB_SIZE)
    assert new.transformer.wte.weight.shape[0] == tokenizer.VOCAB_SIZE
    for name, weight in old.state_dict().items():
        if name not in ("transformer.wte.weight", "lm_head.weight"):
            assert torch.equal(weight, new.state_dict()[name]), name


def test_left_padding_does_not_change_the_output():
    """TRL pads prompts on the left, so padded and unpadded text must score the same."""
    model = LeftPaddedGPT2(tiny_model().config).eval()
    tokens = torch.randint(4, tokenizer.VOCAB_SIZE, (1, 10))
    padding = torch.zeros(1, 4, dtype=torch.long)
    padded = torch.cat([padding, tokens], dim=1)
    mask = torch.cat([padding, torch.ones_like(tokens)], dim=1)
    with torch.no_grad():
        alone = model(input_ids=tokens).logits
        with_padding = model(input_ids=padded, attention_mask=mask).logits[:, 4:]
    assert torch.allclose(alone, with_padding, atol=1e-5)


def test_left_padding_does_not_change_trl_log_probs():
    """TRL's training pass skips the model's forward and calls model.transformer directly."""
    model = LeftPaddedGPT2(tiny_model().config).eval()
    add_fused_lm_head(model)                      # the same patch GRPOTrainer applies
    tokens = torch.randint(4, tokenizer.VOCAB_SIZE, (1, 10))
    padding = torch.zeros(1, 4, dtype=torch.long)
    padded = torch.cat([padding, tokens], dim=1)
    mask = torch.cat([padding, torch.ones_like(tokens)], dim=1)
    with torch.no_grad():
        alone = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                      labels=tokens, fused_lm_head=True).log_probs
        with_padding = model(input_ids=padded, attention_mask=mask,
                             labels=padded.masked_fill(mask == 0, -100), fused_lm_head=True).log_probs
    assert torch.allclose(alone, with_padding[:, 4:], atol=1e-5)


def test_reward():
    rewards = grpo.correct_answer_reward(["A: 46\n", "A: 47\n", "nonsense"], a=[12] * 3, b=[34] * 3)
    assert rewards == [1.0, 0.0, 0.0]


def test_pass_at_k():
    assert evaluate.pass_at_k(0, 64, 8) == 0.0
    assert evaluate.pass_at_k(64, 64, 1) == 1.0
    assert abs(evaluate.pass_at_k(16, 64, 1) - 0.25) < 1e-12


def test_learning_curve_summary():
    summary = evaluate.summarize_learning_curve({0: 0.3, 50: 0.4, 100: 0.5, 150: 0.6})
    assert abs(summary["auc"] - 0.5) < 1e-12
    assert summary["steps_to_plus_20"] == 100
    assert abs(summary["final_gain"] - 0.3) < 1e-12


def test_all_stages_run_end_to_end(tmp_path):
    """A tiny model and tiny data. Checks that the pieces connect, not that it learns."""
    data, runs = tmp_path / "data", tmp_path / "runs"
    sizes = {name: dict(config, n=200 if name == "pretrain" else 16)
             for name, config in arithmetic.SPLITS.items()}
    arithmetic.save_splits(arithmetic.make_splits(0, sizes), data / "arithmetic")
    (data / "tinystories").mkdir()
    tokenizer.encode_documents(["Tom had a red ball."] * 200).tofile(data / "tinystories" / "train.bin")
    (data / "nca").mkdir()
    fake = np.random.default_rng(0).integers(0, nca_data.VOCAB_SIZE, (8, nca_data.STORED_LEN))
    for name in ("train", "val"):
        np.save(data / "nca" / f"{name}.npy", fake.astype(np.uint16))

    common = ["--condition", "nca", "--data", str(data), "--runs", str(runs), "--cpu",
              "--n-layers", "1", "--n-heads", "2", "--embed-dim", "32", "--context-length", "160",
              "--batch-size", "4", "--warmup", "1", "--log-every", "1"]
    pretrain.main(["--stage", "1", "--max-steps", "2", *common])
    # A target window of 0 to 100%, so the untrained model counts as matched.
    pretrain.main(["--stage", "2", "--max-steps", "4", "--eval-every", "2", "--fixed-step", "4",
                   "--target", "0.5", "--tolerance", "0.5", *common])
    run = runs / "nca_s0"
    assert (run / "matched").exists() and (run / "fixed").exists()

    grpo.main(["--run", str(run), "--data", str(data), "--cpu", "--steps", "2",
               "--eval-every", "1", "--problems", "4", "--max-new", "12"])
    evaluate.main(["--run", str(run), "--data", str(data), "--cpu", "--limit", "4", "--samples", "2"])
    results = json.loads((run / "eval.json").read_text())
    assert sorted(results["curve"]) == ["0", "1", "2"]
    assert "test_long" in results["after"]
