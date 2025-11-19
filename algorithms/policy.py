# algorithms/policy.py

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPActorCritic(nn.Module):
    """
    Simple Gaussian actor-critic with an MLP backbone.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 128,
        log_std_init: float = -0.5,
        squash_actions: bool = False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.squash_actions = bool(squash_actions)

        # actor backbone
        self.pi_body = nn.Sequential(
            nn.Linear(self.obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )

        # mean of Gaussian policy
        self.mu = nn.Linear(hidden, self.act_dim)

        # log standard deviation (diagonal Gaussian)
        self.log_std = nn.Parameter(
            torch.ones(self.act_dim) * log_std_init
        )

        # value function
        self.v = nn.Sequential(
            nn.Linear(self.obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal init for linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _dist_params(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute mean and std of diagonal Gaussian policy.
        """
        h = self.pi_body(obs)          # (B, hidden)
        mu = self.mu(h)                # (B, act_dim)
        std = torch.exp(self.log_std).clamp(1e-4, 1.0)
        return mu, std

    @staticmethod
    def _gaussian_log_prob(
        a: torch.Tensor, mu: torch.Tensor, std: torch.Tensor
    ) -> torch.Tensor:
        """Log-probability of diagonal Gaussian, summed over action dims."""
        var = std * std
        log_scale = torch.log(std)
        return -0.5 * (
            ((a - mu) ** 2) / var
            + 2.0 * log_scale
            + math.log(2 * math.pi)
        ).sum(dim=-1)

    @staticmethod
    def _gaussian_entropy(std: torch.Tensor) -> torch.Tensor:
        """Entropy of diagonal Gaussian, summed over action dims."""
        return (torch.log(std) + 0.5 * math.log(2 * math.pi * math.e)).sum(
            dim=-1
        )

    @staticmethod
    def _atanh(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Inverse of tanh with clamping for numerical stability."""
        x = x.clamp(min=-1 + eps, max=1 - eps)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ):
        """
        Sample an action from the current policy.

        Returns:
            a:     (B, act_dim) action (tanh-squashed if enabled)
            logp:  (B,) log pi(a | s)
            v:     (B,) value estimate
        """
        single_input = False
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
            single_input = True

        mu, std = self._dist_params(obs)

        if deterministic:
            a_pre = mu
        else:
            a_pre = mu + std * torch.randn_like(mu)

        if self.squash_actions:
            # a = tanh(a_pre) with change-of-variables correction
            a = torch.tanh(a_pre)
            logp = self._gaussian_log_prob(a_pre, mu, std)
            # log|det da_pre/da| = sum log(1 - tanh(a_pre)^2)
            logp = logp - torch.log(1 - a.pow(2) + 1e-6).sum(dim=-1)
        else:
            a = a_pre
            logp = self._gaussian_log_prob(a, mu, std)

        v = self.v(obs).squeeze(-1)

        if single_input:
            a = a.squeeze(0)
            logp = logp.squeeze(0)
            v = v.squeeze(0)

        return a, logp, v

    def evaluate(
        self,
        obs: torch.Tensor,
        acts: torch.Tensor,
    ):
        """
        Evaluate log-prob, entropy and value for PPO updates.

        Args:
            obs:   (B, obs_dim)
            acts:  (B, act_dim), must match actions returned by act()

        Returns:
            logp_new: (B,)
            entropy:  (B,)
            vpred:    (B,)
        """
        mu, std = self._dist_params(obs)

        if self.squash_actions:
            # buffer stores a = tanh(a_pre), need to recover a_pre
            a_pre = self._atanh(acts)
            logp_new = (
                self._gaussian_log_prob(a_pre, mu, std)
                - torch.log(1 - acts.pow(2) + 1e-6).sum(dim=-1)
            )
        else:
            logp_new = self._gaussian_log_prob(acts, mu, std)

        entropy = self._gaussian_entropy(std)
        vpred = self.v(obs).squeeze(-1)
        return logp_new, entropy, vpred
