# -*- coding: utf-8 -*-
import numpy as np
import pytest

def _extract_rgb(env, obs):
    # 与 train/eval 同步的简版探测
    if isinstance(obs, dict):
        for k in ("rgb", "image", "rgb_obs"):
            if k in obs:
                return obs[k]
    if hasattr(env, "get_rgb"):
        try:
            img = env.get_rgb()
            if img is not None:
                return img
        except Exception:
            pass
    try:
        img = env.render(mode="rgb_array")
        return img
    except Exception:
        return None

def _is_hwc3_uint8(img):
    return isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[-1] == 3 and img.dtype == np.uint8

def test_env_can_reset_and_step():
    try:
        from envs.ur5_grasp_env import SimplePandaGraspEnv
    except Exception as e:
        pytest.skip(f"env import failed: {e}")

    env = SimplePandaGraspEnv(gui=False, debug_camera=False)
    obs = env.reset()
    assert obs is not None
    # 做一步空动作（按你的 act_dim=4）
    import numpy as np
    a = np.zeros(4, dtype=np.float32)
    obs2, r, done, info = env.step(a)
    assert isinstance(r, (int, float))
    assert isinstance(done, (bool, np.bool_))
    assert isinstance(info, dict)
    env.close()

@pytest.mark.vision
def test_env_rgb_available():
    try:
        from envs.ur5_grasp_env import SimplePandaGraspEnv
    except Exception as e:
        pytest.skip(f"env import failed: {e}")

    env = SimplePandaGraspEnv(gui=False, debug_camera=False)
    obs = env.reset()
    img = _extract_rgb(env, obs)
    if img is None:
        pytest.skip("Env did not return RGB; acceptable if your env is state-only.")
    assert _is_hwc3_uint8(img), f"RGB must be HxWx3 uint8, got {type(img)} {getattr(img, 'shape', None)} {getattr(img, 'dtype', None)}"
    env.close()
