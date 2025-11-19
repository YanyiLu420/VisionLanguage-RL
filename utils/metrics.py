# utils/metrics.py

import os
from collections import deque, defaultdict

import numpy as np
import matplotlib.pyplot as plt


# ======================================================================
#  Moving statistics (simple moving average)
# ======================================================================
class MovingStat:
    """
    Simple moving statistics over a fixed-size window.

    Currently tracks:
      - mean
      - count (number of values in the buffer)
    """

    def __init__(self, window: int = 200) -> None:
        self.buf = deque(maxlen=window)

    def add(self, x) -> None:
        self.buf.append(float(x))

    @property
    def mean(self) -> float:
        if not self.buf:
            return 0.0
        return float(sum(self.buf) / len(self.buf))

    @property
    def count(self) -> int:
        return len(self.buf)


# ======================================================================
#  Training metrics recorder
# ======================================================================
class TrainMetrics:
    """
    Utility for tracking training metrics over time.

    It maintains:
      - Episode-level moving averages:
          * episode return
          * episode length
          * episode success rate
      - Step-level moving averages for reward components:
          * r_total, r_dist, r_lift, r_near_grip, r_collision, r_act
      - A simple success EMA
      - Raw per-step logs (r_total, success) for CSV export

    Methods:
      - log_step(reward, info): call at every environment step
      - end_episode(info_last): call once when an episode terminates
      - maybe_log(total_steps, log_interval): print a formatted log line
      - save_plot(path): save episode return + success rate curves
      - dump_csv(path): dump raw (r_total, success) to CSV
    """

    def __init__(self, window: int = 200) -> None:
        # Episode-level metrics (moving averages)
        self.ep_return_ma = MovingStat(window)
        self.ep_len_ma = MovingStat(window)
        self.success_rate_ma = MovingStat(window)

        # Current episode accumulators
        self._cur_ep_ret = 0.0
        self._cur_ep_len = 0

        # Step-level reward components
        self.keys = [
            "r_total",
            "r_dist",
            "r_lift",
            "r_near_grip",
            "r_collision",
            "r_act",
        ]
        self.step_ma = {k: MovingStat(window) for k in self.keys}

        # Separate moving stat for success (quick trend view)
        self.success_ema = MovingStat(window)

        # Raw logs for CSV export
        self.raw = defaultdict(list)

    # ------------------------------------------------------------------
    #  Per-step logging
    # ------------------------------------------------------------------
    def log_step(self, reward, info) -> None:
        """
        Log a single environment step.

        Args:
            reward: scalar reward for this step
            info:   info dict returned by env.step(), expected to contain
                    optional reward components and a "success" flag
        """
        self._cur_ep_ret += float(reward)
        self._cur_ep_len += 1

        # record reward terms if present
        for k in self.keys:
            if k in info:
                self.step_ma[k].add(info[k])

        # success flag at step-level (for EMA)
        succ = 1.0 if info.get("success", False) else 0.0
        self.success_ema.add(succ)

        # raw logs (for CSV)
        self.raw["r_total"].append(info.get("r_total", reward))
        self.raw["success"].append(succ)

    # ------------------------------------------------------------------
    #  Episode termination
    # ------------------------------------------------------------------
    def end_episode(self, info_last=None) -> None:
        """
        Call this when an episode finishes.

        Args:
            info_last: the final info dict of the episode (may contain
                       a "success" flag for episode-level success rate)
        """
        self.ep_return_ma.add(self._cur_ep_ret)
        self.ep_len_ma.add(self._cur_ep_len)

        ep_succ = 1.0 if (info_last and info_last.get("success", False)) else 0.0
        self.success_rate_ma.add(ep_succ)

        # reset accumulators
        self._cur_ep_ret = 0.0
        self._cur_ep_len = 0

    # ------------------------------------------------------------------
    #  Console logging
    # ------------------------------------------------------------------
    def maybe_log(self, total_steps: int, log_interval: int = 2048) -> None:
        """
        Print a formatted log line every `log_interval` steps.

        Args:
            total_steps: global step counter
            log_interval: logging period (in steps)
        """
        if total_steps % log_interval != 0:
            return

        print(
            f"[{total_steps}] "
            f"EpR(MA)={self.ep_return_ma.mean:.2f} "
            f"EpLen(MA)={self.ep_len_ma.mean:.1f} "
            f"Succ(Ep,MA)={self.success_rate_ma.mean:.3f} | "
            f"r_tot={self.step_ma['r_total'].mean:.2f} "
            f"dist={self.step_ma['r_dist'].mean:.2f} "
            f"lift={self.step_ma['r_lift'].mean:.2f} "
            f"near={self.step_ma['r_near_grip'].mean:.2f} "
            f"coll={self.step_ma['r_collision'].mean:.2f} "
            f"act={self.step_ma['r_act'].mean:.2f}"
        )

    # ------------------------------------------------------------------
    #  Plotting
    # ------------------------------------------------------------------
    def save_plot(self, path: str = "reward_curve.png") -> None:
        """
        Save a simple training curve plot (episode return MA and success MA).

        Args:
            path: output file path (PNG recommended)
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        xs = np.arange(1, self.ep_return_ma.count + 1)

        plt.figure(figsize=(8, 4.5))
        plt.plot(xs, list(self.ep_return_ma.buf), label="Episode Return (MA)")
        plt.plot(xs, list(self.success_rate_ma.buf), label="Success Rate (MA)")
        plt.legend()
        plt.xlabel("Episodes")
        plt.ylabel("Value")
        plt.title("Training Curve (Moving Average)")
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()

    # ------------------------------------------------------------------
    #  CSV export
    # ------------------------------------------------------------------
    def dump_csv(self, path: str = "training_log.csv") -> None:
        """
        Dump raw per-step logs (r_total, success) into a CSV file.

        Args:
            path: output CSV path
        """
        import csv

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["r_total", "success"])
            for r, s in zip(self.raw["r_total"], self.raw["success"]):
                writer.writerow([r, s])
