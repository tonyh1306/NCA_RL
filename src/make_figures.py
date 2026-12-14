"""Paper figures 1 to 4, as PDFs (and PNG previews) in figures/.

    python src/make_figures.py

Figure 1 reads data/nca (needs JAX, like nca_data.py). Figures 2 to 4 read the small
log files copied from the GPU machine into figures/logs/<run>/{stage2,val}.jsonl.
Validation accuracy only; no test data is used.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "figures" / "logs"
OUT = ROOT / "figures"

# Fixed categorical slots (validated for colour-blind separation).
NCA, NONE, SHUF = "#257de0", "#f47230", "#00b894"
TEXT, GRID = "#191919", "#e6e6e6"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": "#888888",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "pdf.fonttype": 42, "figure.dpi": 150,
})


def read(run, name):
    """List of (step, accuracy in %) from a run's stage2.jsonl or val.jsonl."""
    path = LOGS / run / f"{name}.jsonl"
    rows = [json.loads(line) for line in open(path)]
    return np.array([(r["step"], 100 * r["val_accuracy"]) for r in rows])


def finish(ax, ylabel, xlabel, ymax=100):
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    for suffix in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{suffix}", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def panel_label(ax, text):
    ax.text(-0.02, 1.07, text, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


# --- Figure 1: NCA data, original and shuffled ----------------------------------------

def figure1(frames_shown=(1, 2, 3, 4, 5, 6)):
    """Same trajectory, original and with its patch tokens shuffled within the sequence.

    Shuffling keeps every 2x2 patch and the overall token counts, but destroys where each
    patch sits in space and time, so the rule that links one frame to the next is gone.
    """
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    import nca_data

    original = np.load(ROOT / "data" / "nca" / "val.npy", mmap_mode="r")[0]
    shuffled = np.load(ROOT / "data" / "nca" / "shuffled_val.npy", mmap_mode="r")[0]
    versions = [("Original", np.asarray(nca_data.decode_frames(original))),
                ("Shuffled", np.asarray(nca_data.decode_frames(shuffled)))]
    cmap = plt.get_cmap("viridis", 10)       # grid cell states; not the series colours used elsewhere

    fig, axes = plt.subplots(2, len(frames_shown), figsize=(6.8, 2.5))
    for r, (label, frames) in enumerate(versions):
        for c, f in enumerate(frames_shown):
            ax = axes[r, c]
            ax.imshow(frames[f], cmap=cmap, vmin=0, vmax=9, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.5)
            if r == 0:
                ax.set_title(f"frame {f}", fontsize=7.5)
        axes[r, 0].set_ylabel(label, fontsize=8)
    fig.subplots_adjust(wspace=0.06, hspace=0.08)
    save(fig, "figure1_nca_original_vs_shuffled")


# --- Figure 2: RL learning curves -----------------------------------------------------

def figure2():
    groups = [("No NCA", NONE, [f"none_lr2e-4/none_s{s}" for s in range(3)]),
              ("NCA", NCA, [f"pool100_lr2e-4/nca_s{s}" for s in range(3)])]
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.axhline(30, color="#888888", linestyle=(0, (4, 3)), linewidth=0.9)
    ax.text(198, 31.5, "matched start, about 30%", ha="right", va="bottom", fontsize=7, color="#555555")
    for label, color, runs in groups:
        curves = [read(r, "val") for r in runs]
        for c in curves:
            ax.plot(c[:, 0], c[:, 1], color=color, linewidth=0.8, alpha=0.45)
        mean = np.mean([c[:, 1] for c in curves], axis=0)
        ax.plot(curves[0][:, 0], mean, color=color, linewidth=2.2, label=f"{label} (mean of 3 seeds)")
        ax.text(curves[0][-1, 0] + 3, mean[-1], label, color=TEXT, va="center", fontsize=7.5)
    ax.set_xlim(0, 200)
    finish(ax, "validation accuracy (%)", "RL step")
    ax.legend(loc="lower right", frameon=False, bbox_to_anchor=(1.0, 0.04))
    save(fig, "figure2_rl_curves")


# --- Figure 3: stage-2 curves ---------------------------------------------------------

def figure3():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)
    panels = [
        ("a  stage-2 learning rate 2e-4", [("No NCA", NONE, [f"none_lr2e-4/none_s{s}" for s in range(3)]),
                                           ("NCA", NCA, [f"pool100_lr2e-4/nca_s{s}" for s in range(3)]),
                                           ("Shuffled NCA", SHUF, [f"pool100_lr2e-4/shuffled_s{s}" for s in range(3)])]),
        ("b  stage-2 learning rate 5e-5", [("No NCA", NONE, [f"none_s{s}" for s in range(3)]),
                                           ("NCA", NCA, [f"pool100/nca_s{s}" for s in range(3)]),
                                           ("Shuffled NCA", SHUF, [f"pool100/shuffled_s{s}" for s in range(3)])]),
    ]
    for ax, (title, groups) in zip(axes, panels):
        ax.axhline(30, color="#888888", linestyle=(0, (4, 3)), linewidth=0.9)
        for label, color, runs in groups:
            for i, run in enumerate(runs):
                c = read(run, "stage2")
                ax.plot(c[:, 0], c[:, 1], color=color, linewidth=0.7, alpha=0.8,
                        label=label if i == 0 else None)
        ax.set_xscale("log")
        ax.set_xlim(100, 20000)
        finish(ax, "validation accuracy (%)", "stage-2 step (log scale)")
        ax.set_title(title, loc="left", fontsize=8.5)
    axes[1].set_ylabel("")
    axes[0].legend(loc="upper left", frameon=False)
    fig.text(0.5, -0.03, "Thin lines are single seeds (3 per condition). Dashed line: 30% matching target. "
             "Runs stop at step 5,000 or at the 30% match plus 3 validations, whichever is later; runs that never match go to 20,000. "
             "In b, the three shuffled runs and NCA seed 2 stay at 0% and lie along the axis.",
             ha="center", fontsize=6.5, color="#555555")
    fig.tight_layout()
    save(fig, "figure3_stage2_curves")


# --- Figure 4: rescaling diagnostic ---------------------------------------------------

def figure4():
    series = [("No NCA", NONE, "-", "none_s0", "none_s0"),
              ("NCA", NCA, ":", "pool100/nca_s0", "pool100/nca_s0"),
              ("NCA, rescaled", NCA, "-", "diag_rescale/nca_s0", "diag_rescale/nca_s0")]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)

    ax = axes[0]
    ax.axhline(30, color="#888888", linestyle=(0, (4, 3)), linewidth=0.9)
    for label, color, style, stage2_run, _ in series:
        c = read(stage2_run, "stage2")
        ax.plot(c[:, 0], c[:, 1], color=color, linestyle=style, linewidth=1.6, label=label)
    ax.set_xscale("log")
    ax.set_xlim(100, 20000)
    finish(ax, "validation accuracy (%)", "stage-2 step (log scale)")
    ax.set_title("a  stage 2 (learning rate 5e-5)", loc="left", fontsize=8.5)
    ax.legend(loc="upper left", frameon=False)

    ax = axes[1]
    ax.axhline(30, color="#888888", linestyle=(0, (4, 3)), linewidth=0.9)
    for label, color, style, _, rl_run in series:
        c = read(rl_run, "val")
        ax.plot(c[:, 0], c[:, 1], color=color, linestyle=style, linewidth=1.6, label=label)
        ax.text(203, c[-1, 1], label, va="center", fontsize=7, color=TEXT)
    ax.set_xlim(0, 200)
    finish(ax, "", "RL step")
    ax.set_title("b  RL from the matched checkpoint", loc="left", fontsize=8.5)
    fig.text(0.5, -0.03, "Seed 0 of each condition. Rescaled: stage-1 attention and MLP weights shrunk to fresh-initialization size "
             "before stage 2.", ha="center", fontsize=6.5, color="#555555")
    fig.tight_layout()
    save(fig, "figure4_rescaling_diagnostic")


if __name__ == "__main__":
    try:
        figure1()
    except Exception as error:         # figure 1 needs JAX and the local NCA data
        print("Figure 1 skipped:", error)
    figure2()
    figure3()
    figure4()
