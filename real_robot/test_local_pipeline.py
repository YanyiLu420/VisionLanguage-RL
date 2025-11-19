# real_robot/test_local_pipeline.py
"""
Local pipeline smoke test (no OpenCV required).

This script verifies the full inference pipeline:
  RGB image  →  vision encoder  →  RL policy  →  target pose (x, y, z, yaw)

It loads a frozen multimodal policy (CLIP + PPO), runs a fake state vector
and a test RGB image through the model, and prints the predicted pose.
"""

import os
import numpy as np
import torch
from PIL import Image

# Import wrapper from policy_freeze.py in the same directory
from policy_freeze import MultiModalPolicyWrapper


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_test_image() -> np.ndarray:
    """
    Load a test RGB image from disk.
    If demo_real_rgb.png does not exist, fall back to a random image.
    Returns: numpy array of shape (H, W, 3), uint8.
    """
    img_path = os.path.join(THIS_DIR, "demo_real_rgb.png")

    if os.path.exists(img_path):
        print(f"[test_local] Loading test image: {img_path}")
        img = Image.open(img_path).convert("RGB")
        return np.array(img, dtype=np.uint8)
    else:
        print("[test_local] demo_real_rgb.png not found. Using random RGB image.")
        return (np.random.rand(240, 320, 3) * 255).astype(np.uint8)


def main() -> None:
    # 1. Load the frozen multimodal policy
    ckpt_path = os.path.join(THIS_DIR, "ppo_clip_frozen.pt")
    print("[test_local] Using frozen policy checkpoint:", ckpt_path)

    policy = MultiModalPolicyWrapper.from_checkpoint(
        ckpt_path=ckpt_path,
        device=DEVICE,
    )

    # 2. Prepare RGB image
    rgb_np = load_test_image()

    # 3. Build a fake state vector (same dimension as simulation)
    #    Example format: [x, y, z, yaw, extra1, extra2]
    state_vec = np.array([0.40, 0.00, 0.20, 0.00, 0.0, 0.0], dtype=np.float32)

    # 4. Text command (not used yet; placeholder for future VLA integration)
    cmd_text = "pick up the cube"

    # 5. Run inference
    pose = policy.predict_pose(
        rgb_np=rgb_np,
        cmd_text=cmd_text,
        state_vec=state_vec,
    )

    print("[test_local] Predicted target pose:")
    print("  x = {:.3f}".format(pose["x"]))
    print("  y = {:.3f}".format(pose["y"]))
    print("  z = {:.3f}".format(pose["z"]))
    print("  yaw = {:.3f}".format(pose["yaw"]))
    print("[test_local] Pipeline test finished.")


if __name__ == "__main__":
    main()
