# NCA pre-pretraining and RL sample efficiency

Code for the question: **does pre-pretraining a small GPT on neural cellular
automaton (NCA) data change what RL (GRPO) can teach it about addition?**

Three conditions are compared: `nca` (NCA data first), `shuffled` (the same
NCA tokens with their order scrambled) and `none` (no stage 1).
Results, tuning notes and every run are in [runlog.md](runlog.md).

## Pipeline

| Stage | What happens | Script |
| --- | --- | --- |
| 1 | Pre-pretrain a ~19M GPT-2 on NCA tokens (skipped for `none`) | `src/pretrain.py --stage 1` |
| 2 | Same mid-training for every condition: TinyStories + addition with worked steps. Saves a checkpoint (`matched/`) when validation accuracy first lands at 30% ± 3 | `src/pretrain.py --stage 2` |
| 3 | GRPO on addition, starting from the matched checkpoint | `src/grpo.py` |
| 4 | Accuracy, pass@k and AUC on held-out sets | `src/evaluate.py` |

Outcome: area under the held-out accuracy curve during RL, compared across conditions.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pytest torch transformers trl datasets accelerate \
    "jax==0.6.2" "flax==0.11.2" "einops==0.8.1" joblib matplotlib
# GPU machine: pip install "jax[cuda12]==0.6.2", and PyTorch 2.7+ built for CUDA 12.8+
```

## Run

Build the data once (data goes to `data/`, not committed):

```bash
python -m pytest tests -q                                  # sanity checks
python src/arithmetic.py --out data/arithmetic             # addition problems and splits
python src/prepare_stories.py                              # TinyStories (1.9 GB download)
python src/nca_data.py --out data/nca --tokens 150000000   # NCA data + shuffled copy
```

Then one run per condition and seed (`<condition>_s<seed>` under `runs/`):

```bash
python src/pretrain.py --stage 1 --condition nca --seed 0   # not needed for `none`
python src/pretrain.py --stage 2 --condition nca --seed 0   # writes matched/ and fixed/
python src/grpo.py --run runs/nca_s0                        # RL from matched/
python src/evaluate.py --run runs/nca_s0                    # the only step that reads test sets
```

Useful options: `--lr` (stage 1 default 6e-4, stage 2 default 5e-5, RL default 1e-7),
`--extra-evals N` (keep training N more validations after the match, to check
the match holds), `--start fixed` (RL from the step-5,000 checkpoint),
`--cpu`, `--val-limit N` for quick tests.

Optional extras:

```bash
python src/make_small_pool.py --rules 100            # NCA data from only 100 rules
python src/frame_loss.py --model runs/<run>/stage1 --sets name=path.npy ...
python src/make_figures.py                           # figures 1 to 4 from figures/logs/
python src/plot_determinism.py                       # how deterministic the NCA rules are
```

To train on the small pool, put the pool's `nca/` folder in a data directory
next to links to `arithmetic/` and `tinystories/`, and pass it with
`--data` and `--runs`.

## Code

| File | Purpose |
| --- | --- |
| `src/nca_data.py` | Simulates NCAs (12x12 grid, 10 colors), turns frames into 2x2-patch tokens, makes the shuffled control |
| `src/nca_ref/` | NCA simulator adapted from a reference implementation (see its LICENSE) |
| `src/arithmetic.py` | Addition problems with worked steps; train/val/test splits |
| `src/prepare_stories.py` | Downloads and encodes TinyStories |
| `src/tokenizer.py` | Character tokenizer for stories and addition |
| `src/model.py` | 6-layer, 512-wide GPT-2; swaps in a fresh vocabulary between stages; left-padding fix for RL |
| `src/pretrain.py` | Stages 1 and 2 with the Hugging Face `Trainer`; matched-checkpoint rule |
| `src/grpo.py` | Stage 3 with TRL `GRPOTrainer` |
| `src/evaluate.py` | Greedy accuracy, pass@k, AUC |
| `src/make_small_pool.py`, `src/frame_loss.py` | Small rule-pool diagnostic |
| `src/make_figures.py`, `src/plot_determinism.py` | Figures |
| `tests/` | pytest checks for each step |
| `figures/` | Paper figures 1 to 4 (PDF, PNG) and the small logs they read |

## Rules for fair comparison

- Test sets (`test_in`, `test_long`) are read only by `evaluate.py`, once per
  run, after all settings are chosen.
- Every condition gets the same settings and the same matched-checkpoint rule.
- Seeds control training noise only; the NCA data itself is generated once.
