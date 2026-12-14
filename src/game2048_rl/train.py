"""PPO training loop: rollouts, updates, TensorBoard logs, checkpoints."""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from game2048_rl.config import PPOConfig
from game2048_rl.env import Vectorized2048Env
from game2048_rl.evaluate import greedy_eval, load_checkpoint
from game2048_rl.models import PolicyValueCNN
from game2048_rl.ppo import RolloutBuffer, apply_update, select_action

_WIN_THRESHOLDS = (2048, 1024, 512)
# Rewards are score-scale (episodes ~480 steps → returns ~46k); scale before
# storage so GAE/values/v_loss live on an O(1) scale. Episode stats stay raw
# (infos["score"] untouched).
_REWARD_SCALE = 1.0 / 1024.0


def _lr_at(cfg: PPOConfig, it: int, total: int) -> float:
    """Cosine LR: ``cfg.lr`` at ``it == 0``, decaying to ~0 at ``total - 1``."""
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * it / max(total - 1, 1)))


def save_checkpoint(
    policy: torch.nn.Module,
    cfg: PPOConfig,
    iteration: int,
    eval_score: float,
    checkpoint_dir: str,
    width: int,
    activation: str,
) -> None:
    """Write ``iter_<N>.pt`` + ``latest.pt``; keep the 3 highest eval scores.

    The payload carries the model state, the full config, the iteration
    number, the greedy ``eval_score``, and the network knobs (``width`` /
    ``activation``) needed to rebuild the architecture on load. Files from
    before the score key count as -inf; ties break toward the newer file.
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    payload = {
        "model": policy.state_dict(),
        "cfg": asdict(cfg),
        "iteration": iteration,
        "eval_score": eval_score,
        "width": width,
        "activation": activation,
    }
    torch.save(payload, os.path.join(checkpoint_dir, f"iter_{iteration}.pt"))
    torch.save(payload, os.path.join(checkpoint_dir, "latest.pt"))
    scored = [
        (
            torch.load(os.path.join(checkpoint_dir, f), map_location="cpu", weights_only=True).get(
                "eval_score", float("-inf")
            ),
            int(f[len("iter_") : -3]),
            f,
        )
        for f in os.listdir(checkpoint_dir)
        if f.startswith("iter_")
    ]
    keep = {f for *_, f in sorted(scored, reverse=True)[:3]}
    for *_, f in scored:
        if f not in keep:
            os.remove(os.path.join(checkpoint_dir, f))


def run_training(
    cfg: PPOConfig,
    iterations: int,
    device: torch.device | str = "cpu",
    width: int = 32,
    activation: str = "gelu",
    eval_every: int = 10,
    resume: str | None = None,
) -> None:
    """Train PPO for ``iterations`` rollout/update cycles.

    Checkpoints go to ``cfg.checkpoint_dir``, TensorBoard logs to
    ``cfg.log_dir``; an greedy evaluation runs every ``eval_every``
    iterations and at the end.

    ``resume``: path of a training checkpoint. Training continues at the
    checkpoint's iteration (``iterations`` stays absolute); the width /
    activation / board-size knobs must match the checkpoint. Adam state is
    not persisted, and RNG reseeds from ``cfg.seed``, so the observation
    stream replays from the seed instead of continuing mid-stream.
    """
    device = torch.device(device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed)

    env = Vectorized2048Env(
        cfg.num_envs, seed=cfg.seed, board_size=cfg.board_size, spawn_p4=cfg.spawn_p4
    )
    start = 0
    if resume is None:
        policy = PolicyValueCNN(
            in_channels=env.obs_shape[0],
            n_actions=env.action_dim,
            width=width,
            board_size=cfg.board_size,
            activation=activation,
        ).to(device)
    else:
        ckpt = torch.load(resume, map_location="cpu", weights_only=True)
        if (
            int(ckpt["width"]) != width
            or ckpt.get("activation", "gelu") != activation
            or int(ckpt["cfg"]["board_size"]) != cfg.board_size
        ):
            raise ValueError(
                f"resume knobs mismatch: checkpoint has width={ckpt['width']} "
                f"activation={ckpt.get('activation', 'gelu')} "
                f"board_size={ckpt['cfg']['board_size']} vs run "
                f"width={width} activation={activation} "
                f"board_size={cfg.board_size}"
            )
        policy, _cfg_ckpt, start = load_checkpoint(resume)
        policy = policy.to(device)
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    buffer = RolloutBuffer(
        cfg.num_envs, cfg.rollout_steps, env.obs_shape, env.action_dim, device
    )
    writer = SummaryWriter(cfg.log_dir)

    obs = torch.as_tensor(env.reset(), device=device)
    lane_steps = np.zeros(cfg.num_envs, dtype=np.int64)

    try:
        for it in range(start, iterations):
            optimizer.param_groups[0]["lr"] = _lr_at(cfg, it, iterations)
            t0 = time.perf_counter()
            ep_scores: list[int] = []
            ep_max_tiles: list[int] = []
            ep_steps: list[int] = []
            for t in range(cfg.rollout_steps):
                mask_t = torch.as_tensor(env.action_mask(), device=device)
                actions, logprobs, values = select_action(policy, obs, mask_t, gen)
                _obs_next, rewards_np, terminals_np, infos = env.step(
                    actions.cpu().numpy()
                )
                buffer.store(
                    t,
                    obs,
                    actions,
                    logprobs,
                    values,
                    torch.as_tensor(rewards_np * _REWARD_SCALE, device=device),
                    torch.as_tensor(terminals_np, device=device),
                    mask_t,
                )
                lane_steps += 1
                done = np.flatnonzero(terminals_np)
                if done.size:
                    ep_scores.extend(infos["score"][done].tolist())
                    ep_max_tiles.extend(infos["max_tile"][done].tolist())
                    ep_steps.extend(lane_steps[done].tolist())
                    lane_steps[done] = 0
                # Partial reset: terminated envs get fresh boards before the
                # next step. Their bootstrap value is the post-reset board's
                # V (standard practice); GAE zeroes the bootstrap on
                # terminals anyway, so the convention is harmless there.
                obs = torch.as_tensor(env.reset(terminals_np), device=device)

            elapsed = time.perf_counter() - t0
            steps_per_s = cfg.num_envs * cfg.rollout_steps / elapsed

            # Bootstrap on the post-final-step boards (no mask needed for
            # the value head).
            with torch.no_grad():
                next_values = policy(obs)[1].squeeze(-1)
            buffer.finish(next_values)
            stats = apply_update(policy, optimizer, buffer, cfg, device)
            buffer.reset()

            # ---- TensorBoard ----
            writer.add_scalar("train/loss_pi", stats["pi_loss"], it)
            writer.add_scalar("train/loss_v", stats["v_loss"], it)
            writer.add_scalar("train/entropy", stats["entropy"], it)
            writer.add_scalar("train/clipfrac", stats["clipfrac"], it)
            writer.add_scalar("train/approx_kl", stats["approx_kl"], it)
            writer.add_scalar("train/steps_per_s", steps_per_s, it)
            if ep_scores:
                mt = np.asarray(ep_max_tiles, dtype=np.int64)
                writer.add_scalar(
                    "episode/mean_score", float(np.mean(ep_scores)), it
                )
                writer.add_scalar("episode/max_score", float(max(ep_scores)), it)
                writer.add_scalar(
                    "episode/max_tile_mean", float(mt.mean()), it
                )
                for th in _WIN_THRESHOLDS:
                    writer.add_scalar(
                        f"episode/win_rate_{th}", float((mt >= th).mean()), it
                    )
                writer.add_scalar(
                    "episode/mean_steps", float(np.mean(ep_steps)), it
                )

            line = (
                f"iter {it + 1}/{iterations} | {steps_per_s:,.0f} steps/s | "
                f"pi_loss {stats['pi_loss']:.4f} | v_loss {stats['v_loss']:.4f} | "
                f"entropy {stats['entropy']:.3f} | kl {stats['approx_kl']:.4f}"
            )
            if ep_scores:
                line += (
                    f" | eps {len(ep_scores)} mean_score {np.mean(ep_scores):.0f}"
                    f" best_tile {mt.max()}"
                )
            if (it + 1) % eval_every == 0 or it + 1 == iterations:
                ev = greedy_eval(
                    policy, cfg, cfg.eval_episodes, device, seed=cfg.seed
                )
                for key, val in ev.items():
                    writer.add_scalar(f"eval/{key}", float(val), it)
                save_checkpoint(
                    policy, cfg, it + 1, ev["mean_score"], cfg.checkpoint_dir, width, activation
                )
                line += (
                    f" | eval mean_score {ev['mean_score']:.0f}"
                    f" mean_tile {ev['mean_max_tile']:.0f}"
                )
            print(line, flush=True)
    finally:
        writer.close()


def main(argv=None) -> int:
    """Console-script entry point."""
    cfg = PPOConfig()
    p = argparse.ArgumentParser(
        prog="train", description="PPO training for 2048"
    )
    p.add_argument("--seed", type=int, default=cfg.seed)
    p.add_argument("--width", type=int, default=32)
    p.add_argument(
        "--activation", type=str, default="gelu", choices=["gelu", "relu", "silu"]
    )
    p.add_argument("--num-envs", type=int, default=cfg.num_envs)
    p.add_argument("--rollout-steps", type=int, default=cfg.rollout_steps)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=cfg.eval_episodes)
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--log-dir", type=str, default=cfg.log_dir)
    p.add_argument("--checkpoint-dir", type=str, default=cfg.checkpoint_dir)
    p.add_argument("--resume", type=str, default=None)
    args = p.parse_args(argv)

    cfg.seed = args.seed
    cfg.num_envs = args.num_envs
    cfg.rollout_steps = args.rollout_steps
    cfg.eval_episodes = args.eval_episodes
    cfg.log_dir = args.log_dir
    cfg.checkpoint_dir = args.checkpoint_dir
    run_training(
        cfg,
        args.iterations,
        device=args.device,
        width=args.width,
        activation=args.activation,
        eval_every=args.eval_every,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())