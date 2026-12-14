"""Loss by frame for a stage-1 model, on several validation sets.

    python src/frame_loss.py --model runs/x/stage1 --sets pool=data/nca_pool100/nca/val.npy heldout=data/nca/val.npy

Each NCA sequence is a series of grid frames that all follow one hidden rule.
This prints the model's average loss on frames 1, 2-3, 4-7, 8-15 and 16-25.

How to read it:
- Loss flat across frames: the model is not using earlier frames to predict later ones.
- Loss low on rules it trained on, but high (worse than guessing, about 9.2) on rules it
  never saw: it memorized those rules and does not infer a rule from context.
- Loss low and falling across frames on unseen rules: it infers the rule from context.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

import nca_data

N_FRAMES = 26       # the 27th frame is cut off by the 1,024-token context
FRAME_GROUPS = [(1, 2), (2, 4), (4, 8), (8, 16), (16, 26)]      # frame index ranges [start, stop)


@torch.no_grad()
def loss_by_frame(model, sequences, device, batch_size=32):
    totals = torch.zeros(N_FRAMES)
    for start in range(0, len(sequences), batch_size):
        ids = torch.tensor(sequences[start:start + batch_size, :1024].astype(np.int64), device=device)
        logits = model(input_ids=ids).logits[:, :-1].float()
        loss = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")   # (batch, 1023)
        loss = F.pad(loss, (1, 0)).cpu()                                   # loss[:, t] is the loss on token t
        frames = loss[:, :N_FRAMES * nca_data.FRAME_LEN].reshape(len(ids), N_FRAMES, nca_data.FRAME_LEN)
        totals += frames.sum(dim=(0, 2))
    return totals / (len(sequences) * nca_data.FRAME_LEN)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sets", nargs="+", required=True, help="name=path.npy ...")
    parser.add_argument("--n", type=int, default=300)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GPT2LMHeadModel.from_pretrained(args.model).to(device).eval()
    for item in args.sets:
        name, path = item.split("=")
        sequences = np.load(path, mmap_mode="r")[:args.n]
        per_frame = loss_by_frame(model, sequences, device)
        groups = "  ".join(f"frames {a}-{b - 1}: {per_frame[a:b].mean():.3f}" for a, b in FRAME_GROUPS)
        print(f"{name:10s} {groups}")


if __name__ == "__main__":
    main()
