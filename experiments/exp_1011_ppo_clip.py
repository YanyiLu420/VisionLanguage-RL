# experiments/exp_11_10_ppo_clip.py

"""
Experiment 10/11: PPO + CLIP with frozen vision backbone.

This script runs a PPO training run using CLIP visual features, with:
  - tuned PPO hyperparameters (clip ratio, lr for policy/value)
  - entropy coefficient annealing
  - frozen vision backbone (only policy head / MLP are trained)

It will invoke train.py and save the checkpoint as ppo_clip.pt.
"""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    train_py = repo_root / "train.py"

    # If you want to adjust total steps or learning rates, modify the args below.
    cmd = [
        sys.executable,
        str(train_py),

        "--device", "auto",
        "--total-steps", "200000",        # 200k environment steps
        "--steps-per-epoch", "2048",
        "--update-epochs", "3",

        # ----- PPO hyperparameters (11/10 experiment) -----
        "--gamma", "0.99",
        "--lam", "0.95",
        "--clip-ratio", "0.15",          # slightly conservative clipping
        "--pi-lr", "3e-4",               # policy learning rate
        "--vf-lr", "1e-3",               # value function learning rate
        "--ent-start", "0.02",           # higher entropy at the beginning
        "--ent-end", "0.0",              # anneal entropy to zero
        "--ent-ratio", "0.5",            # linearly decay over first 50% of training

        # ----- vision setup: CLIP features + frozen backbone -----
        "--use-vision",
        "--vision-model", "ViT-B-32",
        "--freeze-backbone",

        # ----- training stability / logging -----
        "--max-grad-norm", "0.5",        # gradient clipping
        "--ma-window", "20",             # moving average window for logging

        # ----- checkpoint output -----
        "--save-path", "ppo_clip.pt",
    ]

    print("[11/10] Running PPO + CLIP (frozen backbone) experiment...")
    print("Command:\n", " ".join(cmd), "\n")
    subprocess.run(cmd, check=True)
    print("[11/10] Training finished. Checkpoint saved as ppo_clip.pt")


if __name__ == "__main__":
    main()
