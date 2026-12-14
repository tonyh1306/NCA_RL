"""Reinforcement learning on addition, using TRL's GRPOTrainer.

    python src/grpo.py --run runs/none_s0

One "RL step" = sample 8 answers for each of 32 problems, then take 4 updates.
(TRL counts each update as a step, so its step numbers are 4x ours.)
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

import arithmetic
import evaluate
import tokenizer
from evaluate import UPDATES_PER_RL_STEP
from model import LeftPaddedGPT2

ANSWERS_PER_PROBLEM = 8


def correct_answer_reward(completions, a, b, **kwargs):
    """1 if the answer is right, 0 otherwise. TRL passes in the dataset columns a and b."""
    return [arithmetic.reward(x, y, completion) for completion, x, y in zip(completions, a, b)]


class LogValidationAccuracy(TrainerCallback):
    """Each time a checkpoint is saved, also measure greedy accuracy."""

    def __init__(self, hf_tokenizer, problems, log_path):
        self.tokenizer = hf_tokenizer
        self.problems = problems
        self.log_path = log_path

    def on_save(self, args, state, control, model, **kwargs):
        accuracy = evaluate.measure_accuracy(model, self.tokenizer, self.problems)["accuracy"]
        entry = {"step": state.global_step // UPDATES_PER_RL_STEP, "val_accuracy": accuracy}
        print(entry, flush=True)
        with open(self.log_path, "a") as file:
            file.write(json.dumps(entry) + "\n")
        model.train()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train with GRPO.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--start", choices=["matched", "fixed"], default="matched")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--seed", type=int, help="default: taken from the run folder name")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--problems", type=int, default=32, help="problems per RL step")
    parser.add_argument("--lr", type=float, default=1e-7)
    parser.add_argument("--max-new", type=int, default=evaluate.MAX_NEW_TOKENS)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--val-limit", type=int)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    start_dir = args.run / args.start
    if not start_dir.exists():
        raise SystemExit(f"{start_dir} not found. Run stage 2 first.")

    # Runs starting from the fixed-step model get their own folder.
    output_dir = args.run if args.start == "matched" else args.run / "from_fixed"
    checkpoint_dir = output_dir / "rl"
    if checkpoint_dir.exists():
        raise SystemExit(f"{checkpoint_dir} already exists. Move or delete it first.")
    seed = args.seed if args.seed is not None else int(args.run.name.split("_s")[-1])

    model = LeftPaddedGPT2.from_pretrained(start_dir)
    hf_tokenizer = tokenizer.hf_tokenizer()

    problems = evaluate.load_problems(args.data, "rl_train")
    train_dataset = Dataset.from_list(
        [{"prompt": evaluate.make_prompt(a, b), "a": a, "b": b} for a, b in problems])

    config = GRPOConfig(
        output_dir=str(checkpoint_dir),
        # The GRPO objective from the proposal
        loss_type="grpo",
        scale_rewards="group",
        epsilon=0.2,                       # clip range
        beta=0.0,                          # no KL penalty
        # Sampling
        num_generations=ANSWERS_PER_PROBLEM,
        max_completion_length=args.max_new,
        temperature=1.0,
        # Batch: args.problems problems per RL step, split into 4 updates
        per_device_train_batch_size=args.problems * ANSWERS_PER_PROBLEM // UPDATES_PER_RL_STEP,
        steps_per_generation=UPDATES_PER_RL_STEP,
        max_steps=args.steps * UPDATES_PER_RL_STEP,
        # Optimizer
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        weight_decay=0.0,
        max_grad_norm=1.0,
        gradient_checkpointing=False,      # the model is small enough without it
        # Logging and checkpoints
        logging_steps=UPDATES_PER_RL_STEP,
        save_strategy="steps",
        save_steps=args.eval_every * UPDATES_PER_RL_STEP,
        save_only_model=True,
        report_to="none",
        bf16=torch.cuda.is_available() and not args.cpu,
        use_cpu=args.cpu,
        seed=seed,
    )

    val_problems = evaluate.load_problems(args.data, "val", args.val_limit)
    model.save_pretrained(checkpoint_dir / "checkpoint-0")      # the starting point
    trainer = GRPOTrainer(
        model=model,
        args=config,
        reward_funcs=correct_answer_reward,
        train_dataset=train_dataset,
        processing_class=hf_tokenizer,
        callbacks=[LogValidationAccuracy(hf_tokenizer, val_problems, output_dir / "val.jsonl")],
    )
    trainer.train()
    (output_dir / "rl_log.json").write_text(json.dumps(trainer.state.log_history, indent=2))


if __name__ == "__main__":
    main()
