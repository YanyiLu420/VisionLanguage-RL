# -*- coding: utf-8 -*-
import os
import random
import numpy as np
import pytest
import torch

@pytest.fixture(autouse=True)
def _set_seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    yield

@pytest.fixture(scope="session")
def device_cpu():
    return torch.device("cpu")

@pytest.fixture(scope="session")
def has_openclip():
    try:
        import open_clip  # noqa
        return True
    except Exception:
        return False

@pytest.fixture(scope="session")
def has_clip():
    try:
        import clip  # noqa
        return True
    except Exception:
        return False
