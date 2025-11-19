# -*- coding: utf-8 -*-
import numpy as np
import pytest
import torch

@pytest.mark.vision
def test_clip_encoder_build_and_run(device_cpu, has_openclip, has_clip):
    try:
        from algorithms.model import build_vision_encoder
    except Exception as e:
        pytest.skip(f"no vision encoder available: {e}")

    if not (has_openclip or has_clip):
        pytest.skip("Neither open_clip_torch nor openai/clip installed.")

    ve = build_vision_encoder(device=device_cpu)
    img = np.ones((64, 64, 3), dtype=np.uint8) * 127
    emb = ve.encode_images([img])  # [1, D]
    assert isinstance(emb, torch.Tensor)
    assert emb.ndim == 2 and emb.shape[0] == 1
    assert emb.shape[1] >= 256  
    # L2 
    norm = float(emb.norm(dim=-1))
    assert abs(norm - 1.0) < 1e-3
