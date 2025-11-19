# eval_for_video.py
# ----------------------------------------------------
# Run a trained PPO policy and stop at the first successful grasp.
#
# Typical usage (with GUI, easy curriculum=0):
#   python eval_for_video.py \
#       --model ppo_best.pt \
#       --device auto \
#       --gui \
#       --curriculum-level 0
#
# Recommended workflow:
#   1) Start screen recording.
#   2) Run this script with --gui.
#   3) The script will keep running episodes until it finds the first
#      success=1, then it will pause at the final successful pose.
#   4) You can then stop recording and press Enter in the terminal to exit.
# ----------------------------------------------------

import argparse
import time
from typing import Optional

import numpy as np
import torch

from algorithms.policy import MLPActorCritic
from envs.ur5_grasp_env import SimplePandaGraspEnv


# ----------------------------------------------------
#  State extraction
# ----------------------------------------------------
def extract_state(obs) -> np.ndarray:
    """
    Extract the pure state vector from an observation.

    Currently the environment returns:
        {"state": np.array(...), "rgb": image}

    so we primarily take obs["state"].
    """
    if isinstance(obs, dict) and "state" in obs:
        arr = np.asarray(obs["state"], dtype=np.float32)
    else:
        arr = np.asarray(obs, dtype=np.float32)
    return arr


# ----------------------------------------------------
#  Environment construction
# ----------------------------------------------------
def make_env(gui: bool = False, curriculum_level: int = 2):
    """
    Create the grasping environment and set curriculum difficulty.

      0: object is near the table center (easiest) — recommended for video
      1: medium randomization
      2: larger randomization (final difficulty for evaluation)
    """
    env = SimplePandaGraspEnv(
        gui=gui,
        debug_camera=False,
        max_steps=160,
        sim_substeps=8,
    )

    # If the environment supports curriculum, set difficulty
    if hasattr(env, "set_curriculum"):
        try:
            env.set_curriculum(curriculum_level)
            print(f"[VideoEval] Curriculum level set to {curriculum_level}")
        except Exception as e:
            print(f"[VideoEval] set_curriculum failed, ignoring. Reason: {e}")

    obs = env.reset()
    return env, obs


# ----------------------------------------------------
#  Core logic: run until the first successful episode
# ----------------------------------------------------
def run_until_first_success(
    model_path: str,
    device: str = "cpu",
    gui: bool = False,
    curriculum_level: int = 0,
    max_steps: int = 160,
    max_episodes: int = 500,
):
    """
    Run a trained PPO policy and stop at the first successful episode.

    Args:
        model_path: path to the policy weights (e.g., ppo_best.pt)
        device:     "cpu", "cuda", or "auto"
        gui:        whether to enable PyBullet GUI (required for video)
        curriculum_level: difficulty level (0/1/2, use 0 for easy video)
        max_steps:  max steps per episode
        max_episodes: max number of episodes to try before giving up

    Returns:
        (ep_idx, ep_ret, ep_len, final_info) on success,
        or (None, None, None, None) if no success is found.
    """

    # Device selection
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"[VideoEval] Using device: {device}")

    # Environment
    env, obs = make_env(gui=gui, curriculum_level=curriculum_level)

    # Policy architecture (must match training)
    state_dim = extract_state(obs).shape[0]  # e.g., 6-d state
    act_dim = 4                              # action dimension = 4
    ac = MLPActorCritic(state_dim, act_dim).to(device)

    # Load weights
    print(f"[VideoEval] Loading model from: {model_path}")
    state_dict = torch.load(model_path, map_location=device)
    ac.load_state_dict(state_dict)
    ac.eval()
    print("[VideoEval] Model loaded.")

    start_time = time.time()
    total_steps = 0

    # Run episodes until the first success
    for ep in range(1, max_episodes + 1):
        obs = env.reset()
        ep_ret = 0.0
        ep_len = 0
        done = False
        info_last: Optional[dict] = None

        while not done and ep_len < max_steps:
            # 1) Extract state vector
            state_np = extract_state(obs)
            state_t = torch.as_tensor(
                state_np, dtype=torch.float32, device=device
            ).unsqueeze(0)

            # 2) Act with the policy (same interface as in training)
            with torch.no_grad():
                action_t, _, _ = ac.act(state_t)

            # 3) Convert to numpy and step the environment
            action_np = action_t.squeeze(0).cpu().numpy()
            obs, reward, done, info = env.step(action_np)

            ep_ret += float(reward)
            ep_len += 1
            total_steps += 1
            info_last = info

        # End of episode
        if info_last is None:
            info_last = {}

        lift_h = info_last.get("lift_height", float("nan"))
        dist = info_last.get("ee_obj_dist", float("nan"))
        success_flag = bool(info_last.get("success", False))

        print(
            f"[VideoEp {ep:03d}] "
            f"ret={ep_ret:6.3f}  len={ep_len:3d}  "
            f"success={int(success_flag)}  "
            f"lift={lift_h:.3f}  dist={dist:.3f}"
        )

        # If success: freeze at final pose and wait for user input
        if success_flag:
            elapsed = time.time() - start_time
            print("============================================================")
            print("[VideoEval] First SUCCESS found.")
            print(f"[VideoEval] Episode       : {ep}")
            print(f"[VideoEval] Return        : {ep_ret:.3f}")
            print(f"[VideoEval] Length        : {ep_len}")
            print(f"[VideoEval] Final Lift    : {lift_h:.3f}")
            print(f"[VideoEval] Final Dist    : {dist:.3f}")
            print(f"[VideoEval] Total Steps   : {total_steps}")
            print(f"[VideoEval] Time Elapsed  : {elapsed:.1f}s")
            print("============================================================")
            print(
                "You can now stop your screen recording.\n"
                "The GUI will remain on the final successful pose until you press Enter."
            )

            input("[VideoEval] Press Enter in this terminal to close the window and exit...")

            env.close()
            return ep, ep_ret, ep_len, info_last

    # If we did not find any success within max_episodes
    elapsed = time.time() - start_time
    print("=" * 60)
    print("[VideoEval] No successful trajectory found within the episode limit.")
    print(f"[VideoEval] Tried Episodes : {max_episodes}")
    print(f"[VideoEval] Total Steps    : {total_steps}")
    print(f"[VideoEval] Time Elapsed   : {elapsed:.1f}s")
    print("=" * 60)
    env.close()
    return None, None, None, None


# ----------------------------------------------------
#  CLI
# ----------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run PPO policy until first success (for video recording)."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to model weights, e.g., ppo_best.pt.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use: cpu | cuda | auto (default: auto).",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Enable PyBullet GUI. Required for visualization / screen recording.",
    )
    parser.add_argument(
        "--curriculum-level",
        type=int,
        default=0,
        help="Curriculum difficulty level (0/1/2). 0 is recommended for video.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=160,
        help="Maximum steps per episode (default: 160).",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=500,
        help="Maximum number of episodes to search for the first success (default: 500).",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    run_until_first_success(
        model_path=args.model,
        device=args.device,
        gui=args.gui,
        curriculum_level=args.curriculum_level,
        max_steps=args.max_steps,
        max_episodes=args.max_episodes,
    )
