# -*- coding: utf-8 -*-
"""
极小步数的训练冒烟测试（CPU）。默认不跑视觉，快且稳。
若要跑视觉：pytest -m vision --maxfail=1
"""
import os
import importlib
import pytest

@pytest.mark.slow
def test_train_tiny_runs(tmp_path, monkeypatch):
    
    save_path = tmp_path / "ppo_test.pt"
    
    spec = importlib.util.spec_from_file_location("train_module", os.path.abspath("train.py"))
    train_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_module)

    
    train_module.train(
        total_steps=1024,
        steps_per_epoch=512,
        update_epochs=2,
        device="cpu",
        gui=False,
        save_path=str(save_path),
        use_vision=False,  
    )
    assert save_path.exists()
