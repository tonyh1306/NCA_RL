# Run log: NCA pre-pretraining and RL sample efficiency

Does training a small model first on neural cellular automaton (NCA) patterns
make later RL (GRPO) on addition more sample-efficient? See the proposal doc
for the full design. How to run the code is in README.md.

## Tuning notes

Run the `none` pilot first, tune once, then freeze the settings. From the
seed 0 pilot:

- Stage 2 learning rate 5e-5. At 1e-4 and above, accuracy swings by 50+ points.
- GRPO learning rate: 1e-5 destroys the model. At 1e-7, 3e-7 and 1e-6, accuracy
  went from 33% to 84%, 91% and 94% in 100 RL steps. RL learns fast, so the
  budget is 200 steps evaluated every 10 (not 1,000 every 50 as first proposed).
- Batch sizes and `--fixed-step` are still untuned.
- Both of these were tuned on the `none` condition only. A fair comparison gives
  every condition the same tuning budget (see Findings).

Things to know:

- The model is 6 layers, width 512, 8 heads (about 19M parameters). The proposal
  lists width 384 and 6 heads, but that is only about 11M, short of its stated 20M.
- One RL step is 32 problems x 8 answers, then 4 updates. TRL counts updates, so
  its step numbers (and `rl/checkpoint-N` folder names) are 4x the RL step.
- TRL pads prompts on the left, which plain GPT-2 mishandles in training.
  `LeftPaddedGPT2` in `src/model.py` fixes this with a hook on the transformer
  (TRL's fast path skips `forward`, so overriding `forward` is not enough).
  Keep using it for RL; `tests/test_pipeline.py` checks it through TRL's path.
- During RL only validation accuracy is logged. The test-set curve (for AUC) is
  computed afterwards from the checkpoints saved every 10 steps.

## Findings so far

Seed 0 to 2 results on validation accuracy. Nothing here uses the test sets.

**No NCA (3 seeds).** RL works. Accuracy goes from about 30% to 86 to 91% in 200
RL steps; seeds differ by about 5 points.

**NCA stage 1 on the original data (16,000 rules, one pass) did not learn the
rules.** Final loss was 6.12 for NCA and 6.13 for shuffled NCA, the same. Longer
training (10,000 steps) at three learning rates only reached 6.11. The model
learned that tokens repeat within a sequence, nothing about how frames change.
Checks that ruled out a bug:

- The trainer loss equals a hand-computed one-step-ahead loss (no double shift).
- Training on "next frame = this frame" reaches loss 0.001.
- A fair baseline that counts only tokens already seen scores about 8.1, so 6.1 is
  a real use of context. (Counting over the whole sequence gives 5.54, but that
  peeks at future tokens and is not reachable.)

**Downstream effect of that stage 1.** Starting RL at about 30% accuracy, NCA
models reached only 66 to 77% after 200 steps, against 86 to 91% for `none`.
They also needed about 11,000 stage-2 steps to reach 30%, against about 2,800.
The shuffled runs trained with the same stage 1 (`shuffled_s*`) are slow as well:
seed 0 never reached 30% in 20,000 steps. These runs say nothing about NCA
structure, because stage 1 learned none.

**Small rule pool (100 rules, 1,000 trajectories each).** `make_small_pool.py`
builds it; `frame_loss.py` measures it. NCA reaches loss 1.6 on those rules and
shuffled stays at 5.8. On 2,000 rules never seen in training the NCA model
scores 16.9, far worse than guessing, so it memorized the pool and does not
infer rules from context. Name this "memorized rules" in the write-up.

To reproduce those numbers (loss by frame group, seed 0; add `CUDA_VISIBLE_DEVICES=` to run on CPU):

```
python src/frame_loss.py --model runs/pool100/nca_s0/stage1 \
    --sets pool=data/nca_pool100/nca/val.npy heldout=data/nca/val.npy
# pool 1.78 -> 1.60 (frames 1 to 16-25), heldout about 16.9

python src/frame_loss.py --model runs/pool100/shuffled_s0/stage1 \
    --sets pool=data/nca_pool100/nca/shuffled_val.npy heldout=data/nca/shuffled_val.npy
# pool about 5.8 (flat), heldout about 7.4
```

Seed 0 results (`runs/pool100/`): NCA reached 30% at stage-2 step 12,675 (no NCA:
about 2,800); shuffled never did (best 0.2% in 20,000 steps), so it has no
matched checkpoint and no RL run. RL from the NCA checkpoint reached 34 / 43 /
50 / 59% at steps 10 / 50 / 100 / 200 (no NCA: 86-91% at step 200). Step-5,000
accuracy is 1.5% (NCA) and 0% (shuffled), too low for RL to learn from.
Held-out loss during stage 2 (seed 0, steps 400 / 2,000 / 4,000, one-off check):

| | story loss | addition loss |
|---|---|---|
| No NCA | 2.28 / 1.16 / 0.82 | 1.26 / 0.69 / 0.29 |
| NCA | 2.11 / 1.19 / 0.97 | 1.18 / 0.76 / 0.53 |
| Shuffled | 2.39 / 1.79 / 1.40 | 1.88 / 1.05 / 0.96 |

NCA lags no-NCA on both, more on addition. Shuffled lags on both from the start.
**Stage-2 learning rate (all validation accuracy, 100-rule pool).** The 5e-5
rate was tuned on no-NCA only, and it held NCA back. Steps to the first 30% (±3)
checkpoint, and accuracy over the next 3 validations (the "hold"):

| Run | Steps to 30% | Next 3 validations (%) |
|---|---|---|
| No NCA 5e-5, seeds 0 / 1 / 2 | 2,775 / 2,675 / 2,850 | not recorded |
| NCA 5e-5, seeds 0 / 1 / 2 | 12,675 / 5,975 / never (best 0.9%) | not recorded |
| Shuffled 5e-5, seeds 0 / 1 / 2 | never (best 0.2%) in all three | |
| No NCA 1e-4 / 3e-4, seed 0 (pilot) | 2,475 / 1,075 | not recorded |
| NCA 1e-4, seed 0 | 3,550 | 25, 24, 24 |
| Shuffled 1e-4, seed 0 | 18,075 (a brief spike) | 25, 24, 19 |
| NCA 2e-4, seeds 0 / 1 / 2 | 2,000 / 1,525 / 1,775 | 25, 26, 16 / 39, 36, 36 / 23, 4, 16 |
| Shuffled 2e-4, seeds 0 / 1 / 2 | never (best 19%) / 6,350 (fell back) / never (best 0.1%) | seed 1: 16, 28, 17 |
| No NCA 2e-4, seeds 0 / 1 / 2 | 2,200 / 1,200 / 1,825 | 64, 76, 67 / 2, 15, 48 / 40, 31, 68 |

At 2e-4 NCA reaches 96 to 97% by step 5,000 in all three seeds, and its
steps-to-30% (1,525 to 2,000) sit inside the no-NCA range (1,200 to 2,200). At
5e-5 NCA was far slower, so the slowdown was mostly a learning-rate effect.
Shuffled needs far more steps or never gets there, and its weights are about as
large as NCA's, so size cannot explain that gap. The first touch of 30% is a
noisy point on a noisy curve: both NCA and no-NCA often fall back right after it.
The 1e-4 and 3e-4 no-NCA numbers come from pilot logs and have no hold check.

**Why NCA is slower at 5e-5 (diagnostic, seed 0).** Stage 1 leaves attention and
MLP weights about 2.3 times larger than a fresh start (RMS 0.029 for NCA, 0.026
shuffled, 0.013 fresh). At 5e-5 they move less in relative terms than no-NCA
weights (0.119 against 0.165 by step 2,000); at 2e-4 NCA moves 0.225, near what
no-NCA does at 5e-5. In absolute terms NCA moves more, so a second possible
reason is that it must undo what stage 1 learned. These data do not separate the
two. A rescaling test (shrink the stage-1 attention and MLP matrices to
fresh-init size, NCA and shuffled, seed 0, 5e-5) is in `runs/diag_rescale/`;
treat it as a diagnostic, not part of the main comparison.

**RL from the 2e-4 checkpoints (validation accuracy, %).**

| Run | step 10 | 50 | 100 | 200 |
|---|---|---|---|---|
| No NCA 2e-4, seed 0 | 66 | 98 | 100 | 100 |
| No NCA 2e-4, seed 1 | 45 | 80 | 89 | 94 |
| No NCA 2e-4, seed 2 | 83 | 99 | 100 | 100 |
| NCA 2e-4, seeds 0 / 1 / 2 | 36 / 40 / 40 | 54 / 55 / 58 | 66 / 60 / 68 | 75 / 66 / 77 |
| NCA 1e-4, seed 0 | 36 | 46 | 50 | 57 |
| NCA 5e-5, seeds 0 / 1 | 34 / 35 | 43 / 45 | 50 / 52 | 59 / 58 |
| No NCA 5e-5, seeds 0 / 1 / 2 | 43 to 57 | 67 to 76 | 78 to 85 | 86 to 91 |

Matched on accuracy, but not on learning stage: no-NCA checkpoints are
mid-climb (already 66 and 83% after 10 steps), NCA's are not. To remove the
starting point, count RL steps from 40% to 70%. No-NCA gets from at most 40% to
70% within about 60 steps in every run (lower bounds, since it starts above
40%). NCA needs 105 or more steps where it reaches 70% at all, and 6 of 9 NCA
runs never do. The 16,000-rule NCA runs (which learned no rules in stage 1) are
just as slow at RL as the 100-rule ones, so the RL slowdown does not need
learned or memorized structure. Weight size is the leading suspect, untested for RL.

**Test-set results (`evaluate.py`, run once per run, after all choices were made).**
Accuracy in %, `test_in` before and after 200 RL steps; `pass@64` before and
after; AUC is the mean test_in accuracy over the 20 RL checkpoints (x100). Each
run is in `eval.json` in its folder.

| Run | test_in | pass@64 | AUC |
|---|---|---|---|
| **2e-4, 100-rule pool** | | | |
| No NCA, seeds 0 / 1 / 2 | 33→100 / 26→94 / 29→100 | 90→100 / 75→100 / 80→100 | 96 / 85 / 98 |
| NCA, seeds 0 / 1 / 2 | 28→73 / 32→66 / 32→78 | 72→96 / 81→94 / 74→96 | 62 / 58 / 65 |
| **Other learning rates (reported alongside)** | | | |
| NCA 1e-4, seed 0 | 32→62 | 75→93 | 53 |
| NCA 5e-5, seeds 0 / 1 | 30→61 / 27→60 | 74→92 / 74→90 | 52 / 51 |
| No NCA 5e-5, seeds 0 / 1 / 2 | 33→93 / 29→86 / 31→91 | 72→100 / 72→97 / 70→99 | 82 / 74 / 83 |
| NCA 5e-5, 16,000 rules, seeds 0 / 1 / 2 | 31→64 / 28→79 / 28→66 | 65→93 / 66→96 / 64→91 | 54 / 64 / 55 |
| Shuffled 5e-5, 16,000 rules, seeds 1 / 2 | 39→74 / 29→62 | 78→93 / 59→86 | 64 / 52 |

`test_long` (longer problems) was 0% before and after RL in every run except one
no-NCA run (2% after). At 2e-4 the AUC ranges do not overlap: 58 to 65 for NCA,
85 to 98 for no NCA. Shuffled (100-rule pool) never reached a matched checkpoint,
so it has no RL or test result. The 16,000-rule shuffled runs score like the
16,000-rule NCA runs, in line with the finding that the RL slowdown does not need
learned structure. Rescale runs are diagnostics and stay out of this table.

**pass@k on test_in (before → after RL, %), 2e-4 and no-NCA 5e-5.** RL raises
pass@1 a lot for both, and pass@64 less. No-NCA ends at 100% pass@64 and NCA at
94 to 96%, so the NCA models have not become reliable on every problem.

| Run (seeds 0 / 1 / 2) | pass@1 | pass@8 | pass@64 |
|---|---|---|---|
| No NCA 2e-4 | 25→94 / 9→61 / 22→95 | 64→100 / 39→98 / 58→100 | 90→100 / 75→100 / 80→100 |
| NCA 2e-4 | 14→51 / 14→42 / 10→50 | 45→87 / 49→81 / 42→87 | 72→96 / 81→94 / 74→96 |
| No NCA 5e-5 | 6→51 / 5→38 / 8→52 | 31→95 / 29→87 / 37→93 | 72→100 / 72→97 / 70→99 |

**Permutation test, no NCA vs NCA at 2e-4 (3 vs 3, one-sided, exact).** Test AUC:
no NCA 0.96 / 0.85 / 0.98, NCA 0.62 / 0.58 / 0.65, p = 1/20 = 0.05. Final test_in
accuracy gives the same p. With three seeds per side, 0.05 is the smallest p
possible, so this is the strongest result the design can give.

**Rescale diagnostic (seed 0, 5e-5, validation only; not part of the main comparison).**

| Run | Steps to 30% | Next 3 validations (%) | RL 10 / 50 / 100 / 200 | RL AUC (val) |
|---|---|---|---|---|
| NCA, rescaled | 2,850 | 27, 39, 34 | 45 / 58 / 64 / 72 | 62 |
| Shuffled, rescaled | 9,675 | 21, 18, 25 | 37 / 51 / 65 / 74 | 61 |
| NCA, not rescaled | 12,675 (seed 0), 5,975 (seed 1), never (seed 2) | not recorded | 34 / 43 / 50 / 59 (seed 0) | 49 |
| Shuffled, not rescaled | never (seeds 0, 1, 2) | | | |
| No NCA | 2,775 / 2,675 / 2,850 | not recorded | 43 to 57 / 67 to 76 / 78 to 85 / 86 to 91 | 74 to 81 |

Rescaling the stage-1 attention and MLP weights to fresh-init size brought NCA's
stage-2 speed to the no-NCA level, so weight size explains that slowdown. It did
not help RL (72% at step 200, in the range of the unrescaled NCA runs), and
rescaled shuffled is still about 3 times slower than rescaled NCA in stage 2.
Rescaling could also have erased some of what stage 1 learned; one seed cannot
separate those.

**RL learning-rate sweep (validation only; 2e-4 matched checkpoints, seeds 0 / 1 / 2).**
Same checkpoints, 200 steps, only the RL learning rate changes. No test evaluation
was run on the sweep runs (`runs/rl_sweep/`).

| RL lr | Condition | Val AUC (x100) | Mean | RL step where 70% is first reached | Accuracy at step 200 (%) |
|---|---|---|---|---|---|
| 1e-7 (original) | NCA | 63 / 59 / 66 | 62 | 136 / never / 115 | 75 / 66 / 77 |
| 1e-7 | No NCA | 97 / 85 / 98 | 93 | 12 / 28 / 10 | 100 / 94 / 100 |
| 3e-7 | NCA | 76 / 68 / 79 | 75 | 48 / 98 / 40 | 87 / 75 / 90 |
| 3e-7 | No NCA | 99 / 94 / 100 | 98 | 10 / 11 / 10 | 100 / 99 / 100 |
| 1e-6 | NCA | 87 / 77 / 90 | 85 | 18 / 34 / 17 | 95 / 84 / 97 |
| 1e-6 | No NCA | 100 / 98 / 100 | 99 | 10 / 10 / 10 | 100 / 99 / 100 |

A higher RL rate helps NCA a lot (AUC 62 to 85) and no-NCA little, because no-NCA
is already near the ceiling. The gap shrinks from 31 to 14 AUC points but does not
close at 1e-6, the highest rate tried; NCA was still improving there, so the
optimum for NCA may be higher. The 1e-7 setting favored no-NCA, so the headline
RL comparison must be stated with the rate.

**Open points.**

- Stage 2 accuracy swings widely, so a checkpoint at 30% may sit anywhere on its
  learning curve. The fixed-step checkpoint (`fixed/`) is the sensitivity check,
  but at 2e-4 NCA and no-NCA are both near 97 to 100% by step 5,000.
- Shuffled at 2e-4 reached a match only briefly (seed 1, step 6,350) and in no
  other seed. Rescale diagnostics (seed 0, 5e-5): NCA matched at step 2,850 and
  held; shuffled matched at 9,675 and did not hold; RL after rescaling
  stayed at 72 to 74% (step 200), so weight size explains the stage-2 slowdown but
  not the RL one.
- Next steps if the project continues: simpler rules, or a bigger model (about 85M).

## Specifications

Defaults as set in the code. Change them on the command line, not by editing this table.

### Model (`src/model.py`)

| Setting | Value |
| --- | --- |
| Architecture | GPT-2 (`transformers`), trained from scratch |
| Layers | 6 |
| Attention heads | 8 (64 dimensions each) |
| Width | 512 |
| Context length | 1,024 tokens |
| Parameters | about 19M |
| Dropout | 0 everywhere (GRPO compares probabilities before and after an update) |
| NCA vocabulary (Stage 1) | 10,002 tokens |
| Text vocabulary (Stages 2 to 4) | 100 tokens, one per character |

Moving from Stage 1 to Stage 2 keeps every weight except the token embeddings and
output layer, which are replaced with fresh ones for the text vocabulary.

### Stage 1: NCA pre-pretraining (`pretrain.py --stage 1`)

| Setting | Value |
| --- | --- |
| Data | `train.npy` (or `shuffled_train.npy`), one pass |
| Batch size | 64 sequences |
| Learning rate | 6e-4, 200 warmup steps, cosine decay to 10% |
| Weight decay, Adam beta2 | 0.1, 0.95 |
| Gradient clipping | 1.0 |
| Precision | bf16 on GPU |
| Loss | Every token except the first frame |

### Stage 2: stories and addition (`pretrain.py --stage 2`)

| Setting | Value |
| --- | --- |
| Data mix | 70% TinyStories, 30% addition with worked steps |
| Batch size | 64 windows of 1,024 characters |
| Maximum steps | 20,000 |
| Learning rate | 5e-5 (same schedule and optimizer as Stage 1) |
| Validation | Every 25 steps, greedy addition accuracy |
| `matched/` checkpoint | First with validation accuracy 30% plus or minus 3 points |
| `fixed/` checkpoint | Step 5,000 |
| Stops | Once both checkpoints exist |

### Stage 3: GRPO (`grpo.py`)

| Setting | Value |
| --- | --- |
| Start from | `matched/` (or `fixed/` with `--start fixed`) |
| Training problems | `rl_train`, 3 to 5 digit operands |
| RL steps | 200 |
| Per step | 32 problems x 8 answers, 4 updates |
| Sampling temperature | 1.0 |
| Maximum answer length | 128 new tokens |
| Reward | 1 if the final answer is correct, else 0 |
| Advantage | Reward normalized within each group of 8 |
| Clip range | 0.2 |
| KL penalty | None (`beta=0`) |
| Learning rate | 1e-7, constant |
| Weight decay, gradient clipping | 0, 1.0 |
| Validation and checkpoint | Every 10 steps |

### Stage 4: evaluation (`evaluate.py`)

| Setting | Value |
| --- | --- |
| Data | `test_in` (3 to 5 digits), `test_long` (6 to 7 digits) |
| Metrics | Accuracy, pass@k, AUC of the learning curve |
| Samples per problem for pass@k | 64 |
| Checkpoints | Every 10 RL steps |

### Runs

| Setting | Value |
| --- | --- |
| Conditions | `nca`, `shuffled`, `none` |
| Seed | Set per run with `--seed`; the run folder is `runs/<condition>_s<seed>` |
| Tokenizer | Fixed character vocabulary, same for every run |

## NCA data

`src/nca_ref/` holds unmodified copies of the authors' generator
([nca-pre-pretraining](https://github.com/danihyunlee/nca-pre-pretraining), MIT).
`src/nca_data.py` calls it with the settings from their
`scripts/prepretraining/nca_prepretraining.sh`. A test checks that the output is
token-for-token identical to their `generate_nca_dataset`.

Where their script differs from the proposal, the script is followed:

| Setting | Proposal | Script (used) |
| --- | --- | --- |
| Rules | New rule per sequence | 16,000 training rules reused across epochs; 2,000 held-out validation rules |
| Temperature | 0.001 | 1e-4 |
| Burn-in | None | First 10 steps dropped (`--init_rollout_steps 10`) |
| Loss mask | Not specified | First frame only; grid markers are trained on |

Outputs in `data/nca/`: `train.npy`, `val.npy`, `shuffled_train.npy`,
`shuffled_val.npy` (uint16, 1,026 tokens per sequence), `rules.npy`,
`meta.json` and `checks.json`.

This writes one JSONL file per split, plus `pretrain.txt` with every
pretraining problem in full worked-step format:

```text
Q: 48213+3976=
S: 3+6=9 c0 | 1+7=8 c0 | 2+9=11 c1 | 8+3+1=12 c1 | 4+0+1=5 c0
A: 52189
```

## Splits

No problem appears in two splits; `a+b` and `b+a` count as the same problem.
Evaluation sets are drawn first, so later splits can't contain them.

| Split | Problems | Operand digits | Used for |
| --- | --- | --- | --- |
| `test_in` | 1,000 | 3 to 5 | Final results only |
| `test_long` | 1,000 | 6 to 7 | Final results only (length generalization) |
| `val` | 1,000 | 3 to 5 | Choosing the matched checkpoint |
| `rl_train` | 100,000 | 3 to 5 | GRPO training problems |
| `pretrain` | 1,000,000 | 1 to 5 | Mixed into Stage 2 with TinyStories |

Never evaluate on `test_in` or `test_long` until the final evaluation.
