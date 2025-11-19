# train.py
# ----------------------------------------------------
# PPO training script for a grasping task in PyBullet.
#
# Features:
#   - State-only policy by default (6D state).
#   - Optional fusion with CLIP-based vision embeddings.
#   - Optional text-conditioned policy (Sentence-BERT embeddings).
#   - Advantage normalization for more stable learning.
#   - Entropy coefficient annealing (encourage early exploration,
#     then gradually reduce randomness to focus on grasping).
#   - Simple curriculum over object position (easy → harder).
#   - Optional initialization from an existing checkpoint for
#     continued training / fine-tuning.
# ----------------------------------------------------
import os
import time
import argparse
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

# Project modules
from algorithms.model import MLPActorCritic
from algorithms.buffer import RolloutBuffer
from envs.ur5_grasp_env import SimplePandaGraspEnv
from utils.metrics import TrainMetrics

# Optional visual encoder (defined in algorithms/model.py)
try:
    from algorithms.model import build_vision_encoder
    _HAS_VISION = True
except Exception:
    _HAS_VISION = False

# Optional text commands (defined in text/load_text_commands.py)
try:
    from text.load_text_commands import CommandDataset
    _HAS_TEXT = True
except Exception:
    _HAS_TEXT = False


# ----------------------------------------------------
# Environment factory
# ----------------------------------------------------
def make_env(gui: bool = False):
    """Construct environment and return (env, initial_obs)."""
    env = SimplePandaGraspEnv(gui=gui, debug_camera=False, sim_substeps=8)
    obs = env.reset()
    return env, obs


# ----------------------------------------------------
# Entropy coefficient annealing
# ----------------------------------------------------
def anneal_ent_coef(step, total, start=0.015, end=0.005, ratio=0.4):
    """
    Linearly anneal the entropy coefficient from `start` to `end`.

    ratio: fraction of total training steps over which annealing happens.
           After that, the coefficient is kept at `end`.
    """
    t = min(step / (total * ratio), 1.0)
    return start + (end - start) * t


# ----------------------------------------------------
# Observation / image helpers
# ----------------------------------------------------
def extract_state(obs) -> np.ndarray:
    """Extract the pure state vector from the observation."""
    if isinstance(obs, dict) and "state" in obs:
        arr = np.asarray(obs["state"], dtype=np.float32)
    else:
        arr = np.asarray(obs, dtype=np.float32)
    return arr


def extract_rgb(env, obs) -> Optional[np.ndarray]:
    """
    Try to extract an RGB image (H x W x 3, uint8) from the environment / obs.
    Returns None if no image is available.
    """
    # 1) Directly from obs dict
    if isinstance(obs, dict):
        for k in ("rgb", "image", "rgb_obs"):
            if k in obs:
                img = np.asarray(obs[k])
                if img.ndim == 3 and img.shape[-1] == 3:
                    return img

    # 2) env.get_rgb()
    if hasattr(env, "get_rgb"):
        try:
            img = env.get_rgb()
            if img is not None and img.ndim == 3 and img.shape[-1] == 3:
                return img
        except Exception:
            pass

    # 3) Gym-style render('rgb_array')
    try:
        img = env.render(mode="rgb_array")
        if img is not None and img.ndim == 3 and img.shape[-1] == 3:
            return img
    except Exception:
        pass

    return None


def fuse_obs(
    state_np: np.ndarray,
    rgb_np: Optional[np.ndarray],
    ve,                                # VisionEncoder or None
    device: torch.device,
    extra_feats: Optional[torch.Tensor] = None,  # e.g., text embedding
) -> torch.Tensor:
    """
    Concatenate state, optional vision embedding, and optional extra features
    (e.g., text embedding) into a single observation tensor.

    - state:  [S]
    - vision: [D_v]  (if ve is not None and rgb_np is not None)
    - extra:  [D_extra] (e.g., Sentence-BERT embedding)
    """
    obs_t = torch.as_tensor(state_np, dtype=torch.float32, device=device)

    # Vision embedding
    if ve is not None and rgb_np is not None:
        with torch.no_grad():
            emb = ve.encode_images([rgb_np]).squeeze(0)  # [D_v]
        if emb.device != device:
            emb = emb.to(device)
        obs_t = torch.cat([obs_t, emb], dim=-1)

    # Extra features (e.g., text embedding)
    if extra_feats is not None:
        if extra_feats.device != device:
            extra_feats = extra_feats.to(device)
        obs_t = torch.cat([obs_t, extra_feats], dim=-1)

    return obs_t


# ----------------------------------------------------
# Main training function
# ----------------------------------------------------
def train(
    total_steps=1_200_000,
    steps_per_epoch=2048,
    update_epochs=2,
    gamma=0.99,
    lam=0.95,
    clip_ratio=0.18,
    pi_lr=1e-4,
    vf_lr=1e-3,
    ent_coef_start=0.015,
    ent_coef_end=0.005,
    ent_anneal_ratio=0.4,
    seed=0,
    device="cpu",
    save_path="ppo_v1.pt",
    gui=False,

    # Vision options
    use_vision=False,
    vision_model="ViT-B-32",
    freeze_backbone=True,
    vision_normalize=True,

    # Training tricks
    max_grad_norm=1.0,
    log_interval=20480,
    ma_window=200,

    # Optional initialization from checkpoint
    init_from: Optional[str] = None,
):
    """
    PPO training loop.

    Default:
        - State-only training.
    If `use_vision` is True and a visual encoder is available:
        - Fuse state with CLIP-like visual embeddings.
    If CommandDataset is available:
        - Use Sentence-BERT text embeddings as an additional input branch.

    Parameters:
        total_steps:     total number of environment steps
        steps_per_epoch: rollout length before each update
        update_epochs:   number of PPO epochs per batch
        gamma, lam:      discount factor and GAE lambda
        clip_ratio:      PPO clip range
        pi_lr, vf_lr:    learning rates for policy and value
        ent_*:           entropy coefficient annealing schedule
        device:          cpu / cuda
        save_path:       path to save latest checkpoint
        use_vision:      whether to enable vision input
        vision_model:    visual backbone name (see algorithms/model.py)
        freeze_backbone: if True, freeze the visual backbone
        init_from:       optional path to an existing checkpoint to initialize from
    """

    # ------------------------------------------------
    # Seeding
    # ------------------------------------------------
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ------------------------------------------------
    # Device
    # ------------------------------------------------
    device = torch.device(device)
    if str(device) == "cuda" and (not torch.cuda.is_available()):
        print("[Warn] device=cuda requested but CUDA is not available; falling back to cpu.")
        device = torch.device("cpu")

    # ------------------------------------------------
    # Environment and initial observation
    # ------------------------------------------------
    env, obs = make_env(gui=gui)
    base_state_dim = extract_state(obs).shape[0]
    # If your env exposes action_space, you can replace this with env.action_space.shape[0]
    act_dim = 4

    # ------------------------------------------------
    # Optional text commands (Sentence-BERT)
    # ------------------------------------------------
    commands = None
    text_dim = 0
    use_text = False
    if _HAS_TEXT:
        try:
            commands = CommandDataset(device=str(device))
            text_dim = int(commands.embeddings.shape[-1])
            use_text = True
            print(f"[Text] Enabled: {len(commands)} commands, dim={text_dim}")
        except Exception as e:
            print(f"[Text] WARNING: failed to initialize CommandDataset, disabling text branch. Reason: {e}")
            commands = None
            text_dim = 0
            use_text = False
    else:
        print("[Text] Text module not found; training without language input.")

    # ------------------------------------------------
    # Optional vision encoder
    # ------------------------------------------------
    ve = None
    vision_dim = 0
    vision_enabled = False

    if use_vision:
        if not _HAS_VISION:
            print("[Vision] WARNING: --use-vision set but build_vision_encoder not found; falling back to state-only.")
        else:
            try:
                ve = build_vision_encoder(
                    device=device,
                    model_name=vision_model,
                    pretrained="laion2b_s34b_b79k",
                    normalize=vision_normalize,
                    freeze=freeze_backbone,
                )
                # Try to get one frame to confirm we can render RGB
                first_rgb = extract_rgb(env, obs)
                if first_rgb is None:
                    print("[Vision] WARNING: no RGB image from env/obs; falling back to state-only.")
                    ve = None
                else:
                    with torch.no_grad():
                        test_emb = ve.encode_images([first_rgb])
                    vision_dim = int(test_emb.shape[-1])
                    vision_enabled = True
                    print(
                        f"[Vision] Enabled: backbone={vision_model}, "
                        f"dim={vision_dim}, freeze={freeze_backbone}"
                    )
            except Exception as e:
                print(f"[Vision] WARNING: failed to initialize visual encoder, falling back to state-only. Reason: {e}")
                ve = None

    # ------------------------------------------------
    # Final observation dimension & actor-critic
    # ------------------------------------------------
    obs_dim = base_state_dim + (vision_dim if vision_enabled else 0) + text_dim
    ac = MLPActorCritic(obs_dim, act_dim).to(device)
    print(
        f"[Model] Using MLPActorCritic, obs_dim={obs_dim}, act_dim={act_dim} "
        f"({'vision+' if vision_enabled else ''}{'text+' if use_text else ''}state)"
    )

    # Optional: load from existing checkpoint
    if init_from is not None and init_from != "" and os.path.isfile(init_from):
        try:
            state_dict = torch.load(init_from, map_location=device)
            ac.load_state_dict(state_dict)
            print(f"[Init] Loaded weights from {init_from}")
        except Exception as e:
            print(f"[Init] WARNING: failed to load init_from='{init_from}', starting from scratch. Reason: {e}")

    # ------------------------------------------------
    # Optimizers
    # ------------------------------------------------
    pi_params = list(ac.pi_body.parameters()) + list(ac.mu.parameters()) + [ac.log_std]
    pi_opt = torch.optim.Adam(pi_params, lr=pi_lr)
    vf_opt = torch.optim.Adam(ac.v.parameters(), lr=vf_lr)

    buf = RolloutBuffer(obs_dim, act_dim, steps_per_epoch, gamma, lam, device=str(device))

    # ------------------------------------------------
    # Metrics & bookkeeping
    # ------------------------------------------------
    metrics = TrainMetrics(window=ma_window)
    total_steps_counter = 0
    ep_ret, ep_len = 0.0, 0
    rewards_log = []
    best_succ_ma = -1.0

    # ------------------------------------------------
    # Initial fused obs and text command (if enabled)
    # ------------------------------------------------
    if use_text:
        cmd_text, cmd_emb_np = commands[np.random.randint(len(commands))]
        cmd_emb_t = torch.as_tensor(cmd_emb_np, dtype=torch.float32, device=device)
        print(f"[Text] First episode command: '{cmd_text}'")
    else:
        cmd_text, cmd_emb_t = None, None

    state0 = extract_state(obs)
    rgb0 = extract_rgb(env, obs) if vision_enabled else None
    o = fuse_obs(state0, rgb0, ve, device=device, extra_feats=cmd_emb_t)

    start = time.time()

    # ------------------------------------------------
    # Main interaction / update loop
    # ------------------------------------------------
    for step in range(1, total_steps + 1):
        # Policy step
        with torch.no_grad():
            a, logp, v = ac.act(o.unsqueeze(0))  # a: [1, act_dim]
        a_np = a.squeeze(0).cpu().numpy()

        # Env step
        obs2, r, done, info = env.step(a_np)

        state2 = extract_state(obs2)
        rgb2 = extract_rgb(env, obs2) if vision_enabled else None
        o2 = fuse_obs(state2, rgb2, ve, device=device, extra_feats=cmd_emb_t)

        # Store in buffer
        buf.store(o, a.squeeze(0), r, float(done), v.item(), logp.item())

        # Update bookkeeping
        o = o2
        ep_ret += r
        ep_len += 1

        metrics.log_step(r, info)
        total_steps_counter += 1
        metrics.maybe_log(total_steps_counter, log_interval=log_interval)

        # Episode end
        if done:
            metrics.end_episode(info_last=info)
            rewards_log.append(ep_ret)

            # Curriculum: adjust difficulty based on moving-average success rate
            succ_ma = metrics.success_rate_ma.mean
            new_level = 0
            if succ_ma >= 0.40:
                new_level = 2
            elif succ_ma >= 0.20:
                new_level = 1

            if hasattr(env, "set_curriculum"):
                try:
                    env.set_curriculum(new_level)
                except Exception:
                    pass

            cmd_info = f" cmd='{cmd_text}'" if cmd_text is not None else ""
            print(
                f"[Episode Done] ep_ret={ep_ret:.3f} len={ep_len} "
                f"succ_ma={succ_ma:.3f} curriculum_level={new_level}{cmd_info}"
            )

            # Reset episode
            obs = env.reset()
            state0 = extract_state(obs)
            rgb0 = extract_rgb(env, obs) if vision_enabled else None

            if use_text:
                cmd_text, cmd_emb_np = commands[np.random.randint(len(commands))]
                cmd_emb_t = torch.as_tensor(cmd_emb_np, dtype=torch.float32, device=device)
            else:
                cmd_text, cmd_emb_t = None, None

            o = fuse_obs(state0, rgb0, ve, device=device, extra_feats=cmd_emb_t)
            ep_ret, ep_len = 0.0, 0

        # PPO update at the end of each rollout
        if step % steps_per_epoch == 0:
            with torch.no_grad():
                _, _, last_v = ac.act(o.unsqueeze(0))
            batch = buf.finish(last_v.item())

            # Advantage normalization (crucial for stability)
            adv = batch["adv"]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            batch["adv"] = adv

            # PPO updates
            for _ in range(update_epochs):
                logp_new, entropy, vpred = ac.evaluate(batch["obs"], batch["acts"])
                ratio = torch.exp(logp_new - batch["logps"])
                clipped = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * batch["adv"]

                ent_now = anneal_ent_coef(
                    step,
                    total_steps,
                    start=ent_coef_start,
                    end=ent_coef_end,
                    ratio=ent_anneal_ratio,
                )

                loss_pi = -(torch.min(ratio * batch["adv"], clipped)).mean() - ent_now * entropy.mean()
                loss_v = F.mse_loss(vpred, batch["ret"])

                # Single backward pass over shared trunk
                pi_opt.zero_grad(set_to_none=True)
                vf_opt.zero_grad(set_to_none=True)

                total_loss = loss_pi + loss_v
                total_loss.backward()

                if max_grad_norm and max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        list(ac.pi_body.parameters()) + list(ac.mu.parameters()),
                        max_norm=max_grad_norm,
                    )
                    torch.nn.utils.clip_grad_norm_(ac.v.parameters(), max_norm=max_grad_norm)

                pi_opt.step()
                vf_opt.step()

            last_ep_ret = rewards_log[-1] if rewards_log else 0.0
            print(
                f"[{step:7d}] ep_ret={last_ep_ret:.3f} "
                f"len={'NA' if done else ep_len}  "
                f"time={(time.time() - start):.1f}s "
                f"succ_ma={metrics.success_rate_ma.mean:.3f}"
            )

            # Save latest checkpoint
            try:
                torch.save(ac.state_dict(), save_path)
            except Exception as e:
                print(f"[Save] WARNING: failed to save {save_path}: {e}")

            # Save best checkpoint based on moving-average success rate
            cur_succ_ma = metrics.success_rate_ma.mean
            if cur_succ_ma > best_succ_ma:
                best_succ_ma = cur_succ_ma
                try:
                    torch.save(ac.state_dict(), "ppo_best.pt")
                    print(f"[Best] New best_succ_ma={best_succ_ma:.3f}, saved to ppo_best.pt")
                except Exception as e:
                    print(f"[Save] WARNING: failed to save ppo_best.pt: {e}")

    # ------------------------------------------------
    # Wrap up: save plots and logs
    # ------------------------------------------------
    env.close()
    try:
        metrics.save_plot("reward_curve.png")
        metrics.dump_csv("training_log.csv")
        print("Saved reward_curve.png and training_log.csv")
    except Exception as e:
        print(f"[Finalize] WARNING: failed to save plots/logs: {e}")

    try:
        import matplotlib.pyplot as plt

        x = np.arange(len(rewards_log))
        plt.figure()
        plt.plot(x, rewards_log)
        plt.xlabel("Epoch (per steps_per_epoch)")
        plt.ylabel("Episode Return (epoch-sum)")
        plt.tight_layout()
        plt.savefig("reward_curve_raw.png", dpi=150)
        plt.close()
        print("Saved reward_curve_raw.png")
    except Exception as e:
        print(f"[Finalize] WARNING: failed to plot raw reward curve: {e}")


# ----------------------------------------------------
# CLI
# ----------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description="PPO training for UR5/Panda grasping with optional vision/text fusion."
    )
    p.add_argument("--total-steps", type=int, default=1_200_000)
    p.add_argument("--steps-per-epoch", type=int, default=2048)
    p.add_argument("--update-epochs", type=int, default=2)

    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip-ratio", type=float, default=0.18)

    p.add_argument("--pi-lr", type=float, default=1e-4)
    p.add_argument("--vf-lr", type=float, default=1e-3)

    p.add_argument("--ent-start", type=float, default=0.015)
    p.add_argument("--ent-end", type=float, default=0.005)
    p.add_argument("--ent-ratio", type=float, default=0.4)

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu", help="cpu | cuda | auto")
    p.add_argument("--save-path", type=str, default="ppo_v1.pt")
    p.add_argument("--gui", action="store_true", help="Enable PyBullet GUI")

    # Vision options
    p.add_argument("--use-vision", action="store_true", help="Enable vision embedding + state fusion")
    p.add_argument("--vision-model", type=str, default="ViT-B-32", help="Backbone name (see algorithms/model.py)")
    p.add_argument("--freeze-backbone", action="store_true", help="Freeze vision backbone parameters")
    p.add_argument("--no-vision-norm", action="store_true", help="Disable L2 normalization for vision features")

    # Training tricks
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--log-interval", type=int, default=20480)
    p.add_argument("--ma-window", type=int, default=200)

    # Initialization from existing checkpoint
    p.add_argument(
        "--init-from",
        type=str,
        default="",
        help="Optional: path to a checkpoint (e.g., ppo_best.pt) for continued training.",
    )

    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    train(
        total_steps=args.total_steps,
        steps_per_epoch=args.steps_per_epoch,
        update_epochs=args.update_epochs,
        gamma=args.gamma,
        lam=args.lam,
        clip_ratio=args.clip_ratio,
        pi_lr=args.pi_lr,
        vf_lr=args.vf_lr,
        ent_coef_start=args.ent_start,
        ent_coef_end=args.ent_end,
        ent_anneal_ratio=args.ent_ratio,
        seed=args.seed,
        device=args.device,
        save_path=args.save_path,
        gui=args.gui,
        use_vision=args.use_vision,
        vision_model=args.vision_model,
        freeze_backbone=args.freeze_backbone,
        vision_normalize=(not args.no_vision_norm),
        max_grad_norm=args.max_grad_norm,
        log_interval=args.log_interval,
        ma_window=args.ma_window,
        init_from=(args.init_from if args.init_from != "" else None),
    )
