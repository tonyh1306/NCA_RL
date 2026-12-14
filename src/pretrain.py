"""Pretraining with the Hugging Face Trainer.

Stage 1 trains on NCA data (skipped by the "none" condition):
    python src/pretrain.py --stage 1 --condition nca --seed 0

Stage 2 trains every condition on stories and addition:
    python src/pretrain.py --stage 2 --condition nca --seed 0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import GPT2LMHeadModel, Trainer, TrainerCallback, TrainingArguments

import arithmetic
import evaluate
import nca_data
import tokenizer
from model import new_model, with_new_vocabulary

STORY_FRACTION = 0.7        # the other 30% of training examples are addition


class NCADataset(Dataset):
    def __init__(self, path, context_length):
        self.sequences = np.load(path, mmap_mode="r")
        self.context_length = context_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        tokens = torch.tensor(self.sequences[index][:self.context_length].astype(np.int64))
        labels = tokens.clone()             # the model shifts the labels itself
        labels[:nca_data.FRAME_LEN] = -100  # don't train on the first frame: nothing predicts it
        return {"input_ids": tokens, "labels": labels}


class StoriesAndAddition(Dataset):
    """Random windows of text: 70% from TinyStories, 30% from addition problems."""

    def __init__(self, data_dir, context_length, size, seed):
        self.stories = np.memmap(data_dir / "tinystories" / "train.bin", dtype=np.uint8, mode="r")
        problems = evaluate.load_problems(data_dir, "pretrain")
        self.additions = tokenizer.encode_documents(arithmetic.full_text(a, b) for a, b in problems)
        self.context_length = context_length
        self.size = size
        self.seed = seed

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, index])
        data = self.stories if rng.random() < STORY_FRACTION else self.additions
        start = rng.integers(0, len(data) - self.context_length)
        tokens = torch.tensor(data[start:start + self.context_length].astype(np.int64))
        return {"input_ids": tokens, "labels": tokens.clone()}


def training_arguments(args, output_dir, max_steps):
    return TrainingArguments(
        output_dir=str(output_dir),
        max_steps=max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_steps=args.warmup,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.1},
        weight_decay=0.1,
        adam_beta2=0.95,
        max_grad_norm=1.0,
        bf16=torch.cuda.is_available() and not args.cpu,
        use_cpu=args.cpu,
        logging_steps=args.log_every,
        save_strategy="no",          # we save checkpoints ourselves
        report_to="none",
        seed=args.seed,
    )


def run_stage1(args, run_dir):
    if args.condition == "none":
        raise SystemExit("The 'none' condition skips stage 1. Use --stage 2.")

    prefix = "shuffled_" if args.condition == "shuffled" else ""
    train_data = NCADataset(args.data / "nca" / f"{prefix}train.npy", args.context_length)
    val_data = NCADataset(args.data / "nca" / f"{prefix}val.npy", args.context_length)
    max_steps = args.max_steps or len(train_data) // args.batch_size    # one epoch

    model = new_model(nca_data.VOCAB_SIZE, args.n_layers, args.n_heads,
                      args.embed_dim, args.context_length)
    trainer = Trainer(model=model, args=training_arguments(args, run_dir / "trainer", max_steps),
                      train_dataset=train_data, eval_dataset=val_data)
    trainer.train()
    print("Validation:", trainer.evaluate())
    model.save_pretrained(run_dir / "stage1")


class SaveByAccuracy(TrainerCallback):
    """Every few steps, measure addition accuracy and save the model.

    matched/  the first model with validation accuracy near the target (30%)
    fixed/    the model at step --fixed-step
    Training stops once we have both.
    """

    def __init__(self, args, run_dir):
        self.args = args
        self.run_dir = run_dir
        self.val_problems = evaluate.load_problems(args.data, "val", args.val_limit)
        self.tokenizer = tokenizer.hf_tokenizer()
        self.found_match = False
        self.match_step = None
        self.overshot = False

    def on_step_end(self, training_args, state, control, model, **kwargs):
        step = state.global_step
        if step % self.args.eval_every != 0 and step != self.args.fixed_step:
            return

        model.eval()
        metrics = evaluate.measure_accuracy(model, self.tokenizer, self.val_problems)
        model.train()
        accuracy = metrics["accuracy"]
        entry = {"step": step, "val_accuracy": accuracy, "by_length": metrics["by_length"]}
        print(entry, flush=True)
        with open(self.run_dir / "stage2.jsonl", "a") as file:
            file.write(json.dumps(entry) + "\n")
        model.save_pretrained(self.run_dir / "stage2" / f"checkpoint-{step}")

        low = self.args.target - self.args.tolerance
        high = self.args.target + self.args.tolerance
        if not self.found_match and low <= accuracy <= high:
            model.save_pretrained(self.run_dir / "matched")
            self.found_match = True
            self.match_step = step
            print(f"Found the matched checkpoint at step {step}.")
        elif not self.found_match and accuracy > high and not self.overshot:
            self.overshot = True
            print("WARNING: accuracy jumped past the target window. Use a smaller --eval-every.")

        if step == self.args.fixed_step:
            model.save_pretrained(self.run_dir / "fixed")

        # Optionally keep evaluating after the match, to see whether 30% holds (stage2.jsonl logs it).
        hold_until = (self.match_step or 0) + self.args.extra_evals * self.args.eval_every
        if (self.found_match or self.overshot) and step >= max(self.args.fixed_step, hold_until):
            control.should_training_stop = True


def run_stage2(args, run_dir):
    torch.manual_seed(args.seed + 1)
    if args.condition == "none":
        model = new_model(tokenizer.VOCAB_SIZE, args.n_layers, args.n_heads,
                          args.embed_dim, args.context_length)
    else:
        pretrained = GPT2LMHeadModel.from_pretrained(run_dir / "stage1")
        model = with_new_vocabulary(pretrained, tokenizer.VOCAB_SIZE)

    max_steps = args.max_steps or 20_000
    train_data = StoriesAndAddition(args.data, model.config.n_positions,
                                    size=max_steps * args.batch_size, seed=args.seed)
    callback = SaveByAccuracy(args, run_dir)
    Trainer(model=model, args=training_arguments(args, run_dir / "trainer", max_steps),
            train_dataset=train_data, callbacks=[callback]).train()

    if not callback.found_match:
        print("WARNING: no model landed in the target window, so there is no matched/ folder.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Pretrain the model.")
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True)
    parser.add_argument("--condition", choices=["nca", "shuffled", "none"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--cpu", action="store_true")

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, help="default: 6e-4 (stage 1), 5e-5 (stage 2)")
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--max-steps", type=int,
                        help="default: one epoch (stage 1) or 20,000 (stage 2)")
    parser.add_argument("--log-every", type=int, default=50)

    # Stage 2 checkpoints
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--fixed-step", type=int, default=5000)
    parser.add_argument("--extra-evals", type=int, default=0,
                        help="keep training for this many more validations after the matched checkpoint")
    parser.add_argument("--target", type=float, default=0.30)
    parser.add_argument("--tolerance", type=float, default=0.03)
    parser.add_argument("--val-limit", type=int)

    # Model size
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--context-length", type=int, default=1024)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.lr is None:
        # Above 5e-5, stage 2 accuracy swings too wildly to stop near 30%.
        args.lr = 6e-4 if args.stage == 1 else 5e-5
    torch.manual_seed(args.seed)
    run_dir = args.runs / f"{args.condition}_s{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == 1:
        run_stage1(args, run_dir)
    else:
        run_stage2(args, run_dir)


if __name__ == "__main__":
    main()
