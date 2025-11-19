import torch

class RolloutBuffer:
    def __init__(self, obs_dim, act_dim, size, gamma=0.99, lam=0.95, device="cpu"):
        self.device = device
        self.gamma, self.lam = gamma, lam
        self.ptr = 0
        self.max_size = size
        self.obs = torch.zeros((size, obs_dim), dtype=torch.float32, device=device)
        self.acts = torch.zeros((size, act_dim), dtype=torch.float32, device=device)
        self.rews = torch.zeros(size, dtype=torch.float32, device=device)
        self.dones = torch.zeros(size, dtype=torch.float32, device=device)
        self.vals = torch.zeros(size, dtype=torch.float32, device=device)
        self.logps = torch.zeros(size, dtype=torch.float32, device=device)

    def store(self, obs, act, rew, done, val, logp):
        assert self.ptr < self.max_size
        self.obs[self.ptr] = obs
        self.acts[self.ptr] = act
        self.rews[self.ptr] = rew
        self.dones[self.ptr] = done
        self.vals[self.ptr] = val
        self.logps[self.ptr] = logp
        self.ptr += 1

    def finish(self, last_val):
        # GAE
        adv = torch.zeros_like(self.rews, device=self.device)
        lastgaelam = 0
        for t in reversed(range(self.ptr)):
            nextnonterminal = 1.0 - self.dones[t]
            nextvalues = last_val if t == self.ptr - 1 else self.vals[t+1]
            delta = self.rews[t] + self.gamma * nextvalues * nextnonterminal - self.vals[t]
            lastgaelam = delta + self.gamma * self.lam * nextnonterminal * lastgaelam
            adv[t] = lastgaelam
        ret = adv + self.vals[:self.ptr]
        # 标准化 advantage
        adv = (adv[:self.ptr] - adv[:self.ptr].mean()) / (adv[:self.ptr].std() + 1e-8)
        batch = dict(
            obs=self.obs[:self.ptr],
            acts=self.acts[:self.ptr],
            logps=self.logps[:self.ptr],
            adv=adv,
            ret=ret
        )
        # 清空 ptr
        self.ptr = 0
        return batch
