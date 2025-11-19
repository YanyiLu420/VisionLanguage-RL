# -*- coding: utf-8 -*-
import numpy as np
import torch
import pytest

def test_policy_forward_shapes(device_cpu):
    from algorithms.policy import MLPActorCritic
    obs_dim, act_dim = 6, 4
    ac = MLPActorCritic(obs_dim, act_dim).to(device_cpu)
    obs = torch.zeros(2, obs_dim, dtype=torch.float32, device=device_cpu)
    with torch.no_grad():
        a, logp, v = ac.act(obs)  
        
        assert a.shape[0] == 2 and a.shape[-1] == act_dim
        assert v.shape[0] == 2
