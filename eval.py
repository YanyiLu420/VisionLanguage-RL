# eval.py
# ----------------------------------------------------
# Evaluate a trained PPO policy in the SimplePandaGraspEnv.
#
# Default evaluation is state-only (6D). Curriculum level
# is 0 by default to make recording stable demo videos easier.
#
# Example:
#   python eval.py --model ppo_best.pt --episodes 50 --gui
# ----------------------------------------------------

import argparse
import time
from typing import Optional

import numpy as np
import torch

from algorithms.policy import MLPActorCritic
from envs.ur5_grasp_env import SimplePandaGraspEnv


# ----------------------------------------------------
# Extract state from observation
# ----------------------------------------------------
def extract_state(obs) -> np.ndarray:
    """
    Extract the pure state vector from the environment observation.

    The environment returns:
        {"state": np.array(...), "rgb": image}

    so we primarily take obs["state"].
    """
    if isinstance(obs, dict) and "state" in obs:
        arr = np.asarray(obs["state"], dtype=np.float32)
    else:
        arr = np.asarray(obs, dtype=np.float32)
    return arr


# ----------------------------------------------------
# Create environment
# ----------------------------------------------------
def make_env(gui: bool = False, curriculum_level: int = 0):
    """
    Create the grasping environment and optionally set the curriculum level.

    curriculum_level:
        0: object near center — easiest (recommended for demo videos)
        1: medium randomization
        2: larger randomization — full evaluation difficulty
    """
    env = SimplePandaGraspEnv(
        gui=gui,
        debug_camera=False,
        max_steps=160,
        sim_substeps=8,
    )

    if hasattr(env, "set_curriculum"):
        try:
            env.set_curriculum(curriculum_level)
            print(f"[Eval] Curriculum level set to {curriculum_level}")
        except Exception as e:
            print(f"[Eval] WARNING: set_curriculum failed ({e}).")

    obs = env.reset()
    return env, obs


# ----------------------------------------------------
# Main evaluation logic
# ----------------------------------------------------
def evaluate(
    model_path: str,
    episodes: int = 100,
    device: str = "cpu",
    gui: bool = False,
    curriculum_level: int = 0,
    max_steps: int = 160,
):
    """
    Evaluate a PPO policy on the grasping environment.

    Parameters:
        model_path: path to model weights (.pt)
        episodes:   number of episodes to evaluate
        device:     cpu | cuda | auto
        gui:        whether to enable PyBullet GUI
        curriculum_level: evaluation difficulty (0/1/2)
        max_steps:  max steps per episode

    Returns:
        success_rate, avg_return, avg_length
    """

    # ------------------------------------------------
    # Device
    # ------------------------------------------------
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"[Eval] Using device: {device}")

    # ------------------------------------------------
    # Environment
    # ------------------------------------------------
    env, obs = make_env(gui=gui, curriculum_level=curriculum_level)

    # ------------------------------------------------
    # Policy network (must match training)
    # ------------------------------------------------
    state_dim = extract_state(obs).shape[0]   # typically 6
    act_dim = 4                               # 4D action
    ac = MLPActorCritic(state_dim, act_dim).to(device)

    # Load weights
    print(f"[Eval] Loading model: {model_path}")
    state_dict = torch.load(model_path, map_location=device)
    ac.load_state_dict(state_dict)
    ac.eval()

    # ------------------------------------------------
    # Stats
    # ------------------------------------------------
    success_count = 0
    returns = []
    lengths = []
    last_infos = []

    start_time = time.time()

    # ------------------------------------------------
    # Evaluation loop
    # ------------------------------------------------
    for ep in range(1, episodes + 1):
        obs = env.reset()
        ep_ret = 0.0
        ep_len = 0
        done = False
        info_last: Optional[dict] = None

        while not done and ep_len < max_steps:
            state_np = extract_state(obs)
            state_t = torch.as_tensor(
                state_np, dtype=torch.float32, device=device
            ).unsqueeze(0)

            with torch.no_grad():
                a_t, _, _ = ac.act(state_t)

            action = a_t.squeeze(0).cpu().numpy()
            obs, reward, done, info = env.step(action)

            ep_ret += float(reward)
            ep_len += 1
            info_last = info

        # Log episode data
        succ = bool(info_last.get("success", False)) if info_last is not None else False
        if succ:
            success_count += 1

        returns.append(ep_ret)
        lengths.append(ep_len)
        last_infos.append(info_last or {})

        print(
            f"[Ep {ep:03d}/{episodes}] "
            f"ret={ep_ret:7.3f}  len={ep_len:3d}  "
            f"success={int(succ)}  "
            f"lift={info_last.get('lift_height', float('nan')):.3f}  "
            f"dist={info_last.get('ee_obj_dist', float('nan')):.3f}"
        )

    # ------------------------------------------------
    # Summary
    # ------------------------------------------------
    success_rate = success_count / episodes
    mean_ret = float(np.mean(returns)) if returns else 0.0
    mean_len = float(np.mean(lengths)) if lengths else 0.0
    elapsed = time.time() - start_time

    print("=" * 60)
    print(f"[Eval Summary] Episodes      : {episodes}")
    print(f"[Eval Summary] Success Count : {success_count}")
    print(f"[Eval Summary] Success Rate  : {success_rate * 100:.2f}%")
    print(f"[Eval Summary] Avg Return    : {mean_ret:.3f}")
    print(f"[Eval Summary] Avg Length    : {mean_len:.1f}")
    print(f"[Eval Summary] Time Elapsed  : {elapsed:.1f}s")
    print("=" * 60)

    env.close()
    return success_rate, mean_ret, mean_len


# ----------------------------------------------------
# CLI
# ----------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate PPO policy on Panda/UR5 grasp environment.")
    parser.add_argument("--model", type=str, required=True, help="Path to PPO model (.pt)")
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes to evaluate")
    parser.add_argument("--device", type=str, default="auto", help="cpu | cuda | auto")
    parser.add_argument("--gui", action="store_true", help="Enable PyBullet GUI")
    parser.add_argument(
        "--curriculum-level",
        type=int,
        default=0,
        help="Difficulty level (0=easiest, 2=hardest)",
    )
    parser.add_argument("--max-steps", type=int, default=160, help="Max steps per episode")
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        episodes=args.episodes,
        device=args.device,
        gui=args.gui,
        curriculum_level=args.curriculum_level,
        max_steps=args.max_steps,
    )
