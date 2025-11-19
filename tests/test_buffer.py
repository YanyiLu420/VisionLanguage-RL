# -*- coding: utf-8 -*-
import numpy as np
import torch

def test_rollout_buffer_basic(device_cpu):
    from algorithms.buffer import RolloutBuffer
    obs_dim, act_dim, steps = 6, 4, 64
    buf = RolloutBuffer(obs_dim, act_dim, steps_per_epoch=steps, gamma=0.99, lam=0.95, device=device_cpu)

    for t in range(steps):
        obs = torch.zeros(obs_dim, dtype=torch.float32, device=device_cpu)
        act = torch.zeros(act_dim, dtype=torch.float32, device=device_cpu)
        rew = float(np.sin(t))
        done = float(t == steps - 1)
        val = float(t / steps)
        logp = float(-t / 100.0)
        buf.store(obs, act, rew, done, val, logp)

    last_v = 0.0
    batch = buf.finish(last_v)
  
    for k in ["obs", "acts", "adv", "ret", "logps"]:
        assert k in batch
        assert batch[k].shape[0] == steps
