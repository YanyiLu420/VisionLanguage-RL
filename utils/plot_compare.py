# utils/plot_compare.py
"""
Compare two training runs (e.g., state-only vs vision+state) using CSV logs.

Inputs:
    - Two CSV logs exported from train.py
      (e.g., logs_state.csv and logs_vision.csv)

Output:
    - A comparison figure (PNG) with:
        * Top: Episode return curves
        * Bottom: Success rate curves (if available)

The script tries to be robust to different column names by matching
common variants in a case-insensitive way.
"""

import argparse
import os
import csv
import math
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt


def _pick_col(header: List[str], candidates: List[str]) -> Optional[str]:
    """
    Try to find the first matching column name from `candidates`
    in the CSV header (case-insensitive). Returns the original header
    string if found, otherwise None.
    """
    lower = [h.lower() for h in header]
    for cand in candidates:
        if cand.lower() in lower:
            return header[lower.index(cand.lower())]
    return None


def _read_series(csv_path: str) -> Tuple[List[float], List[float], List[float]]:
    """
    Read a CSV log and extract:
        x_steps, reward_curve, succ_curve

    - x_steps: monotonically increasing steps/epoch index for the x-axis
    - reward_curve: episode return or smoothed return
    - succ_curve: success rate curve (empty list if not found)

    The function is tolerant to different column names and missing fields.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    with open(csv_path, "r", newline="") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        raise ValueError(f"CSV is empty: {csv_path}")

    header = rows[0]
    data = rows[1:]

    # Try to pick a reasonable x-axis: step / steps / iter / epoch / etc.
    x_col = _pick_col(
        header,
        ["step", "steps", "iter", "iteration", "epoch", "timestep"],
    )
    # Reward candidates: ep_ret_ma / ep_return / reward_ma / reward / etc.
    r_col = _pick_col(
        header,
        [
            "ep_ret_ma",
            "episode_return_ma",
            "return_ma",
            "ep_return",
            "episode_return",
            "ep_ret",
            "reward_ma",
            "reward_avg",
            "reward",
        ],
    )
    # Success candidates: succ_ma / success_rate / success
    s_col = _pick_col(
        header,
        ["succ_ma", "success_rate_ma", "success_rate", "success"],
    )

    # X-axis: if nothing found, use simple 0..N-1
    if x_col is None:
        x = list(range(len(data)))
    else:
        x = []
        idx = header.index(x_col)
        for r in data:
            try:
                x.append(float(r[idx]))
            except Exception:
                x.append(float(len(x)))

    # Reward series
    reward: List[float] = []
    if r_col is not None:
        idx_r = header.index(r_col)
        for r in data:
            try:
                reward.append(float(r[idx_r]))
            except Exception:
                reward.append(float("nan"))
    else:
        # If the log doesn't contain any reward-related column,
        # we fill with NaN.
        reward = [float("nan")] * len(x)

    # Success series
    succ: List[float] = []
    if s_col is not None:
        idx_s = header.index(s_col)
        for r in data:
            try:
                succ.append(float(r[idx_s]))
            except Exception:
                succ.append(float("nan"))
    else:
        succ = []  # empty list indicates no success info

    return x, reward, succ


def _smooth(y: List[float], k: int = 11) -> List[float]:
    """
    Simple window smoothing that ignores NaN values.

    Args:
        y: data series
        k: window size (should be odd for symmetric smoothing)

    Returns:
        Smoothed series with the same length as y.
    """
    if not y:
        return y
    n = len(y)
    k = max(1, k)
    half = k // 2
    out: List[float] = []
    for i in range(n):
        s = 0.0
        c = 0
        for j in range(i - half, i + half + 1):
            if 0 <= j < n:
                v = y[j]
                if not (isinstance(v, float) and math.isnan(v)):
                    s += v
                    c += 1
        out.append(s / c if c > 0 else float("nan"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare state-only vs vision+state training logs."
    )
    parser.add_argument(
        "--state",
        required=True,
        help="CSV log for state-only run (e.g., logs_state.csv).",
    )
    parser.add_argument(
        "--vision",
        required=True,
        help="CSV log for vision+state run (e.g., logs_vision.csv).",
    )
    parser.add_argument(
        "--out",
        default="comparison_plot.png",
        help="Output figure filename (PNG).",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=11,
        help="Smoothing window size (odd integer).",
    )
    args = parser.parse_args()

    x_s, r_s, s_s = _read_series(args.state)
    x_v, r_v, s_v = _read_series(args.vision)

    # Independently use the original x-axes for each run.
    r_s_sm = _smooth(r_s, args.smooth)
    r_v_sm = _smooth(r_v, args.smooth)

    if s_s:
        s_s_sm = _smooth(s_s, args.smooth)
    else:
        s_s_sm = []
    if s_v:
        s_v_sm = _smooth(s_v, args.smooth)
    else:
        s_v_sm = []

    # Plot
    fig = plt.figure(figsize=(9.5, 7.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[2, 1.3], hspace=0.25)

    # Top: episode return
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(x_s, r_s_sm, label="State-only: Episode Return (smoothed)")
    ax1.plot(x_v, r_v_sm, label="Vision+State: Episode Return (smoothed)")
    ax1.set_xlabel("Steps / Epochs")
    ax1.set_ylabel("Episode Return")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    # Bottom: success rate (if available)
    ax2 = fig.add_subplot(gs[1, 0])
    drew_any = False
    if s_s_sm:
        ax2.plot(x_s, s_s_sm, label="State-only: Success Rate (smoothed)")
        drew_any = True
    if s_v_sm:
        ax2.plot(x_v, s_v_sm, label="Vision+State: Success Rate (smoothed)")
        drew_any = True

    if drew_any:
        ax2.set_xlabel("Steps / Epochs")
        ax2.set_ylabel("Success Rate")
        ax2.set_ylim(0.0, 1.05)
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="best")
    else:
        ax2.axis("off")
        ax2.text(
            0.5,
            0.5,
            "No success-rate column found in CSVs",
            ha="center",
            va="center",
            fontsize=12,
            alpha=0.7,
        )

    fig.suptitle(
        "State-only vs Vision+State — Training Comparison",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0.00, 1, 0.97])

    fig.savefig(args.out, dpi=180)
    print(f"[OK] Saved comparison figure -> {args.out}")


if __name__ == "__main__":
    main()
