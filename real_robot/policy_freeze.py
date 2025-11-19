# real_robot/policy_freeze.py

"""
Utility for wrapping a trained PPO policy + CLIP vision encoder
into a MultiModalPolicyWrapper that can be used on a real robot
or in local scripts.

Usage:

1) Run this file as a script:

    python real_robot/policy_freeze.py

   This will:
     - load PPO weights from ppo_best.pt
     - pack them into a simple payload
     - save to real_robot/ppo_clip_frozen.pt

2) Import the wrapper in another script:

    from real_robot.policy_freeze import MultiModalPolicyWrapper

    policy = MultiModalPolicyWrapper.from_checkpoint("real_robot/ppo_clip_frozen.pt")
    pose = policy.predict_pose(rgb_np, cmd_text, state_vec)

   where predict_pose returns a target pose (x, y, z, yaw).
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Add repo root to sys.path so that algorithms.model can be imported
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.model import MLPActorCritic, build_vision_encoder  # type: ignore

CKPT_IN_SIM = ROOT / "ppo_best.pt"
CKPT_FROZEN = ROOT / "real_robot" / "ppo_clip_frozen.pt"


# ======================================================================
#   MultiModalPolicyWrapper: for real-robot / local inference
# ======================================================================
class MultiModalPolicyWrapper:
    """
    Wrapper that bundles:
      * a frozen CLIP-based vision encoder
      * an MLPActorCritic that consumes [state, vision, (optional) text]
        and outputs a 4D action [dx, dy, dz, dyaw]

    predict_pose():
      - builds a multimodal observation from state + RGB
      - forwards it through the actor
      - integrates the 4D delta on top of the current pose
    """

    def __init__(
        self,
        state_dim: int,
        vision_dim: int,
        text_dim: int,
        act_dim: int,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.state_dim = state_dim
        self.vision_dim = vision_dim
        self.text_dim = text_dim
        self.act_dim = act_dim

        # 1) frozen CLIP-based vision encoder
        self.vision_encoder = build_vision_encoder(
            device=self.device,
            model_name="ViT-B-32",
            pretrained="laion2b_s34b_b79k",
            normalize=True,
            freeze=True,
        )
        # expected feature dim (typically 512)
        assert int(self.vision_encoder.dim) == self.vision_dim, (
            f"vision_dim mismatch: encoder={self.vision_encoder.dim}, "
            f"ckpt={self.vision_dim}"
        )

        # 2) actor-critic with matching multimodal input dims
        obs_dim = self.state_dim + self.vision_dim + self.text_dim
        self.ac = MLPActorCritic(
            obs_dim=obs_dim,
            act_dim=self.act_dim,
            state_dim=self.state_dim,
            vision_dim=self.vision_dim,
            text_dim=self.text_dim,
        ).to(self.device)
        self.ac.eval()

        # 3) optional observation normalization
        self.obs_mean: Optional[torch.Tensor] = None
        self.obs_std: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # factory from checkpoint
    # ------------------------------------------------------------------
    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str,
        obs_norm_path: Optional[str] = None,
        device: Optional[torch.device] = None,
    ) -> "MultiModalPolicyWrapper":
        """
        Construct a wrapper from a saved checkpoint.

        ckpt_path:
            path to a checkpoint that contains either:
              - {"ac_state": <state_dict>} or
              - <state_dict> directly
        obs_norm_path:
            optional .npz file with "mean" and "std" arrays for obs normalization
        """
        device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        _path = Path(ckpt_path)
        if not _path.is_absolute():
            _path = ROOT / _path
        ckpt_path = str(_path.resolve())

        data: Any = torch.load(ckpt_path, map_location=device)
        if isinstance(data, dict) and "ac_state" in data:
            ac_state = data["ac_state"]
        elif isinstance(data, dict):
            ac_state = data
        else:
            raise RuntimeError(f"Unexpected checkpoint format: {type(data)}")

        # infer dimensions from weight shapes
        state_w = ac_state["state_proj.weight"]          # [hidden, state_dim]
        hidden, state_dim = state_w.shape

        vision_dim = 0
        if "vision_proj.weight" in ac_state:
            vision_dim = ac_state["vision_proj.weight"].shape[1]

        text_dim = 0
        if "text_proj.weight" in ac_state:
            text_dim = ac_state["text_proj.weight"].shape[1]

        act_dim = ac_state["mu.weight"].shape[0]

        print("[MultiModalPolicyWrapper] inferred dims:")
        print(f"  state_dim = {state_dim}")
        print(f"  vision_dim = {vision_dim}")
        print(f"  text_dim   = {text_dim}")
        print(f"  act_dim    = {act_dim}")
        print(f"  hidden     = {hidden}")

        wrapper = cls(
            state_dim=state_dim,
            vision_dim=vision_dim,
            text_dim=text_dim,
            act_dim=act_dim,
            device=device,
        )

        missing, unexpected = wrapper.ac.load_state_dict(
            ac_state, strict=False
        )
        print("[MultiModalPolicyWrapper] load_state_dict done.")
        print("  missing keys   :", missing)
        print("  unexpected keys:", unexpected)

        # optional obs normalization
        if obs_norm_path is not None and os.path.exists(obs_norm_path):
            arr = np.load(obs_norm_path)
            wrapper.obs_mean = torch.as_tensor(
                arr["mean"], dtype=torch.float32, device=device
            )
            wrapper.obs_std = torch.as_tensor(
                arr["std"], dtype=torch.float32, device=device
            )
            print(
                "[MultiModalPolicyWrapper] loaded obs_norm from",
                obs_norm_path,
            )

        return wrapper

    # ------------------------------------------------------------------
    # observation construction
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _make_obs_tensor(
        self, rgb_np: np.ndarray, state_vec: np.ndarray
    ) -> torch.Tensor:
        """
        Build a single multimodal observation tensor:
          - vision feature from RGB
          - clipped state vector
          - optional zero text feature (placeholder)
        """
        # vision: [D]
        vision_feat = self.vision_encoder.vision_encode_one(rgb_np).to(
            self.device
        )
        # state: [state_dim]
        state = torch.as_tensor(
            state_vec[: self.state_dim],
            dtype=torch.float32,
            device=self.device,
        )

        parts = [state, vision_feat]

        # placeholder for text branch if present in the checkpoint
        if self.text_dim > 0:
            text_feat = torch.zeros(
                self.text_dim, dtype=torch.float32, device=self.device
            )
            parts.append(text_feat)

        obs = torch.cat(parts, dim=-1).unsqueeze(0)  # [1, obs_dim]

        if self.obs_mean is not None and self.obs_std is not None:
            obs = (obs - self.obs_mean) / (self.obs_std + 1e-8)

        return obs

    # ------------------------------------------------------------------
    # main API: predict a target pose
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_pose(
        self,
        rgb_np: np.ndarray,
        cmd_text: str,
        state_vec: np.ndarray,
    ) -> Dict[str, float]:
        """
        Predict a target pose (x, y, z, yaw) given:
          - rgb_np: H x W x 3 uint8 image
          - cmd_text: textual command (not yet used; reserved for VLA)
          - state_vec: current pose/state vector [x, y, z, yaw, ...]

        The network outputs a 4D delta [dx, dy, dz, dyaw] which is
        integrated on top of the current pose with fixed scaling.
        """
        obs = self._make_obs_tensor(rgb_np, state_vec)
        action, _, _ = self.ac.act(obs)  # [1, 4]
        action = action[0].cpu().numpy()
        dx, dy, dz, dyaw = action.tolist()

        # simple scaling: deltas in meters / radians
        SCALE_POS = 0.05   # ~5 cm per step
        SCALE_YAW = 0.5    # ~0.5 rad per step

        x0, y0, z0, yaw0 = (
            state_vec[0],
            state_vec[1],
            state_vec[2],
            state_vec[3],
        )
        x = float(x0 + dx * SCALE_POS)
        y = float(y0 + dy * SCALE_POS)
        z = float(z0 + dz * SCALE_POS)
        yaw = float(yaw0 + dyaw * SCALE_YAW)

        return {"x": x, "y": y, "z": z, "yaw": yaw}


# ======================================================================
#   Utility: freeze sim PPO weights into a simpler checkpoint payload
# ======================================================================
def freeze_and_save(
    src_ckpt: Path = CKPT_IN_SIM,
    dst_ckpt: Path = CKPT_FROZEN,
) -> None:
    """
    Load PPO weights from src_ckpt (e.g. ppo_best.pt) and save a compact
    payload with only 'ac_state' into dst_ckpt. This is intended for
    downstream real-robot inference.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[policy_freeze] loading PPO checkpoint from: {src_ckpt}")

    data: Any = torch.load(str(src_ckpt), map_location=device)
    if isinstance(data, dict) and "ac_state" in data:
        ac_state = data["ac_state"]
    elif isinstance(data, dict):
        ac_state = data
    else:
                raise RuntimeError("Unexpected format for ppo_best.pt")

    payload = {"ac_state": ac_state}
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(dst_ckpt))
    print(f"[policy_freeze] saved frozen policy to: {dst_ckpt}")
    print("[policy_freeze] done.")


if __name__ == "__main__":
    freeze_and_save()
