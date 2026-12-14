"""Accuracy metrics, and the final test-set evaluation.

    python src/evaluate.py --run runs/none_s0
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from transformers import GPT2LMHeadModel

import arithmetic
import tokenizer

MAX_NEW_TOKENS = 128
UPDATES_PER_RL_STEP = 4      # see grpo.py


def load_problems(data_dir, split, limit=None):
    """A list of (a, b) addition problems."""
    with open(Path(data_dir) / "arithmetic" / f"{split}.jsonl") as file:
        rows = [json.loads(line) for line in file]
    return [(row["a"], row["b"]) for row in rows][:limit]


def make_prompt(a, b):
    return tokenizer.BOS + arithmetic.prompt(a, b)


def generate(model, hf_tokenizer, prompts, sample=False, batch_size=256):
    """The model's completion (as text) for each prompt. Greedy unless sample=True."""
    sampling = {"do_sample": True, "temperature": 1.0, "top_k": 0} if sample else {"do_sample": False}
    completions = []
    for start in range(0, len(prompts), batch_size):
        batch = hf_tokenizer(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                             return_token_type_ids=False).to(model.device)
        output = model.generate(**batch, **sampling, max_new_tokens=MAX_NEW_TOKENS,
                                pad_token_id=hf_tokenizer.pad_token_id,
                                eos_token_id=hf_tokenizer.eos_token_id)
        new_tokens = output[:, batch["input_ids"].shape[1]:]
        completions += hf_tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return completions


# --- Metrics -----------------------------------------------------------------

def measure_accuracy(model, hf_tokenizer, problems):
    """Greedy exact-match accuracy, overall and by operand length."""
    completions = generate(model, hf_tokenizer, [make_prompt(a, b) for a, b in problems])

    predictions = []
    results_by_length = defaultdict(list)
    for (a, b), text in zip(problems, completions):
        correct = arithmetic.reward(a, b, text) == 1.0
        longest_operand = max(len(str(a)), len(str(b)))
        results_by_length[longest_operand].append(correct)
        predictions.append({
            "a": a,
            "b": b,
            "completion": text,
            "correct": correct,
            "malformed": arithmetic.parse_answer(text) is None,
        })

    return {
        "accuracy": sum(p["correct"] for p in predictions) / len(predictions),
        "by_length": {length: sum(results) / len(results)
                      for length, results in sorted(results_by_length.items())},
        "format_error_rate": sum(p["malformed"] for p in predictions) / len(predictions),
        "predictions": predictions,
    }


def pass_at_k(n_correct, n_samples, k):
    """Chance that at least one of k samples is correct, estimated without bias
    from n_correct correct answers out of n_samples."""
    n_wrong = n_samples - n_correct
    if n_wrong < k:
        return 1.0
    return 1.0 - math.comb(n_wrong, k) / math.comb(n_samples, k)


def measure_pass_at_k(model, hf_tokenizer, problems, n_samples=64):
    prompts = []
    for a, b in problems:
        prompts += [make_prompt(a, b)] * n_samples
    completions = generate(model, hf_tokenizer, prompts, sample=True)

    correct_counts = []
    for i, (a, b) in enumerate(problems):
        samples = completions[i * n_samples:(i + 1) * n_samples]
        n_correct = sum(arithmetic.reward(a, b, text) == 1.0 for text in samples)
        correct_counts.append(n_correct)

    results = {}
    for k in (1, 2, 4, 8, 16, 32, 64):
        if k <= n_samples:
            scores = [pass_at_k(n, n_samples, k) for n in correct_counts]
            results[k] = sum(scores) / len(scores)
    return results


def summarize_learning_curve(curve):
    """`curve` maps RL step to accuracy. AUC is the mean accuracy after step 0."""
    start = curve[0]
    later_steps = sorted(step for step in curve if step > 0)

    steps_to_plus_20 = None
    for step in later_steps:
        if curve[step] >= start + 0.20 - 1e-9:
            steps_to_plus_20 = step
            break

    return {
        "start_accuracy": start,
        "auc": sum(curve[s] for s in later_steps) / len(later_steps) if later_steps else math.nan,
        "steps_to_plus_20": steps_to_plus_20,
        "final_gain": curve[later_steps[-1]] - start if later_steps else 0.0,
    }


# --- Final evaluation of one run ---------------------------------------------

def checkpoint_step(path):
    """The RL step of a folder named checkpoint-<TRL step>."""
    return int(path.name.split("-")[1]) // UPDATES_PER_RL_STEP


def evaluate_run(run_dir, data_dir, device, limit=None, n_samples=64):
    """Score every RL checkpoint on test_in. The first and last checkpoints are
    also scored on the longer problems and on pass@k."""
    checkpoints = sorted((run_dir / "rl").glob("checkpoint-*"), key=checkpoint_step)
    if not checkpoints:
        raise SystemExit(f"No checkpoints in {run_dir / 'rl'}. Run grpo.py first.")

    hf_tokenizer = tokenizer.hf_tokenizer()
    test_in = load_problems(data_dir, "test_in", limit)
    test_long = load_problems(data_dir, "test_long", limit)
    results = {"curve": {}}

    with open(run_dir / "predictions.jsonl", "w") as predictions_file:

        def score(model, step, split, problems):
            metrics = measure_accuracy(model, hf_tokenizer, problems)
            for prediction in metrics.pop("predictions"):
                row = {"step": step, "set": split, **prediction}
                predictions_file.write(json.dumps(row) + "\n")
            return metrics

        for path in checkpoints:
            model = GPT2LMHeadModel.from_pretrained(path).to(device).eval()
            step = checkpoint_step(path)
            in_metrics = score(model, step, "test_in", test_in)
            results["curve"][step] = in_metrics["accuracy"]
            print(f"step {step:5d}  test_in accuracy {in_metrics['accuracy']:.1%}", flush=True)

            if path == checkpoints[0]:
                label = "before"
            elif path == checkpoints[-1]:
                label = "after"
            else:
                continue
            results[label] = {
                "test_in": in_metrics,
                "test_long": score(model, step, "test_long", test_long),
                "pass_at_k": measure_pass_at_k(model, hf_tokenizer, test_in, n_samples),
            }

    results.update(summarize_learning_curve(results["curve"]))
    (run_dir / "eval.json").write_text(json.dumps(results, indent=2))
    return results


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate one run on the test sets.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--limit", type=int, help="only use the first N problems")
    parser.add_argument("--samples", type=int, default=64, help="samples per problem for pass@k")
    args = parser.parse_args(argv)

    device = "cpu" if args.cpu else default_device()
    results = evaluate_run(args.run, args.data, device, args.limit, args.samples)
    for name in ("start_accuracy", "auc", "steps_to_plus_20", "final_gain"):
        print(f"{name}: {results[name]}")


if __name__ == "__main__":
    main()
