# tests/test_env_rewards.py
"""
Unit tests for the dense reward shaping in SimplePandaGraspEnv.

These tests check that:
  1) Moving towards the object gives higher reward than moving away.
  2) Near + closed gripper triggers a positive r_near_grip.
  3) Lifting the object yields a non-negative r_lift and lift_height.
  4) Collisions trigger a negative r_collision penalty.
"""

import os
import sys
import numpy as np

# Add repo root to path so we can import envs.ur5_grasp_env
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

from envs.ur5_grasp_env import SimplePandaGraspEnv


def _rollout_with_fixed_action(env: SimplePandaGraspEnv, action: np.ndarray, n: int = 10):
    """
    Reset the environment and apply the same action for n steps.
    Returns the average reward and the last info dict.
    """
    env.reset()
    total_reward = 0.0
    info = {}
    for _ in range(n):
        _, r, _, info = env.step(action)
        total_reward += r
    return total_reward / float(n), info


def test_dense_reward_directional():
    """
    Moving towards the object should yield higher reward than moving away.
    """
    env = SimplePandaGraspEnv(gui=False)

    # Simple heuristic: +x direction as "towards", -x as "away".
    # The env internally scales action deltas, so we just use +/-1 here.
    towards = np.array([+1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    away = np.array([-1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    r_towards, info_t = _rollout_with_fixed_action(env, towards, n=10)
    r_away, info_a = _rollout_with_fixed_action(env, away, n=10)

    print("towards:", r_towards, info_t)
    print("away   :", r_away, info_a)

    assert r_towards > r_away, "Dense reward does not encourage moving towards the object."

    env.close()


def test_near_grip_triggers():
    """
    When the end-effector is near the object AND the gripper is closing,
    r_near_grip should become positive.
    """
    env = SimplePandaGraspEnv(gui=False)
    env.reset()

    reached_close_range = False

    # Move towards the object using a simple greedy direction controller
    # until we are within ~4 cm of the object (or hit the step limit).
    for _ in range(200):
        ee = env._get_ee_pos()
        obj = env._get_obj_pos()
        delta = obj - ee
        dist = float(np.linalg.norm(delta))

        if dist < 0.04:
            reached_close_range = True
            break

        v = delta / (np.linalg.norm(delta) + 1e-8)
        action = np.array([v[0], v[1], v[2], 0.0], dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
        env.step(action)

    # Now close the gripper at the current pose
    _, _, _, info = env.step(np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32))
    env.close()

    assert reached_close_range, "Failed to get within 4 cm of the object. Check motion / IK logic."
    assert info["r_near_grip"] > 0.0, (
        f"Near + closed reward did not trigger. "
        f"Current dist={info.get('ee_obj_dist', '?')}."
    )


def test_lift_reward_positive():
    """
    Lifting the object upward should produce non-negative lift reward
    and a non-negative lift_height.
    """
    env = SimplePandaGraspEnv(gui=False)
    env.reset()

    # Heuristic: move in +x direction for a while, then close gripper,
    # then command an upward action.
    for _ in range(60):
        env.step(np.array([+1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    # Close gripper
    env.step(np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32))

    # Move upward
    _, _, _, info = env.step(np.array([0.0, 0.0, +1.0, -1.0], dtype=np.float32))
    env.close()

    assert info["r_lift"] >= 0.0, "Lift reward should be non-negative for upward motion."
    assert info["lift_height"] >= 0.0, "lift_height should be non-negative."


def test_collision_penalty_triggers():
    """
    For aggressive downward motions, we expect collisions (e.g. with the table)
    and thus a negative r_collision term at least once.
    """
    env = SimplePandaGraspEnv(gui=False)
    env.reset()

    collision_rewards = []
    for _ in range(40):
        _, _, _, info = env.step(np.array([0.0, 0.0, -1.0, 0.0], dtype=np.float32))
        collision_rewards.append(info["r_collision"])

    env.close()

    assert min(collision_rewards) < 0.0, "Collision penalty did not trigger or is too small."
