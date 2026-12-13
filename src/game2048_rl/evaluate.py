"""Greedy-policy evaluation and CLI entry point."""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from game2048_rl.config import PPOConfig
from game2048_rl.env import Vectorized2048Env
from game2048_rl.models import PolicyValueCNN


@torch.no_grad()
def greedy_eval(
    policy: torch.nn.Module,
    cfg: PPOConfig,
    episodes: int,
    device: torch.device | str,
    seed: int = 0,
) -> dict:
    """Run ``episodes`` greedy episodes (argmax over masked logits).

    Episodes run in parallel lanes on a single ``Vectorized2048Env`` with
    ``min(episodes, 64)`` sub-envs, stepping until ``episodes`` episodes
    have terminated. Lanes whose episode just finished are restarted via
    the partial-reset path and keep running ("padding") until the target
    count is reached; lanes still mid-episode at that point are simply
    discarded. The env is seeded with ``seed`` for determinism, and the
    policy is put in eval mode (restored afterwards).

    Returns a dict with ``mean_score``, ``median_score``, ``p10``,
    ``p90``, ``max_score``, ``mean_max_tile``, ``win_rate_2048`` /
    ``win_rate_1024`` / ``win_rate_512`` (fraction of episodes whose final
    max tile reaches the threshold), ``mean_steps`` and ``episodes``.
    """
    if episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {episodes}")
    device = torch.device(device)
    was_training = policy.training
    policy.eval()
    n_envs = min(episodes, 64)
    env = Vectorized2048Env(
        n_envs, seed=seed, board_size=cfg.board_size, spawn_p4=cfg.spawn_p4
    )
    scores: list[int] = []
    max_tiles: list[int] = []
    steps: list[int] = []
    obs = torch.as_tensor(env.reset(), device=device)
    lane_steps = np.zeros(n_envs, dtype=np.int64)
    while len(scores) < episodes:
        mask_t = torch.as_tensor(env.action_mask(), device=device)
        logits, _ = policy(obs, mask_t)
        actions = logits.argmax(dim=-1).cpu().numpy()
        obs_np, _rewards, terminals, infos = env.step(actions)
        obs = torch.as_tensor(obs_np, device=device)
        lane_steps += 1
        done = np.flatnonzero(terminals)
        if done.size:
            scores.extend(infos["score"][done].tolist())
            max_tiles.extend(infos["max_tile"][done].tolist())
            steps.extend(lane_steps[done].tolist())
            lane_steps[done] = 0
            # Padding: restart finished lanes and keep stepping them.
            obs = torch.as_tensor(env.reset(terminals), device=device)
    if was_training:
        policy.train()

    s = np.asarray(scores, dtype=np.float64)
    mt = np.asarray(max_tiles, dtype=np.int64)
    st = np.asarray(steps, dtype=np.float64)
    return {
        "mean_score": float(s.mean()),
        "median_score": float(np.median(s)),
        "p10": float(np.percentile(s, 10)),
        "p90": float(np.percentile(s, 90)),
        "max_score": float(s.max()),
        "mean_max_tile": float(mt.mean()),
        "win_rate_2048": float((mt >= 2048).mean()),
        "win_rate_1024": float((mt >= 1024).mean()),
        "win_rate_512": float((mt >= 512).mean()),
        "mean_steps": float(st.mean()),
        "episodes": len(scores),
    }


def load_checkpoint(path: str) -> tuple[PolicyValueCNN, PPOConfig, int]:
    """Rebuild the policy from a training checkpoint.

    Network shape comes from the checkpoint itself (``state_dict`` shapes
    for width/in_channels/n_actions, the saved ``activation`` knob, and
    ``cfg.board_size``), never from CLI defaults.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = PPOConfig(**ckpt["cfg"])
    state = ckpt["model"]
    policy = PolicyValueCNN(
        in_channels=int(state["stem.0.weight"].shape[1]),
        n_actions=int(state["policy_head.weight"].shape[0]),
        width=int(state["stem.0.weight"].shape[0]),
        board_size=cfg.board_size,
        activation=ckpt.get("activation", "gelu"),
    )
    policy.load_state_dict(state)
    policy.eval()
    return policy, cfg, int(ckpt.get("iteration", -1))


def latest_checkpoint(checkpoint_dir: str) -> str:
    """Path of the highest-numbered ``iter_<N>.pt``, else ``latest.pt``."""
    numbered = [
        f
        for f in os.listdir(checkpoint_dir)
        if f.startswith("iter_") and f.endswith(".pt")
    ]
    if numbered:
        best = max(numbered, key=lambda f: int(f[len("iter_") : -3]))
        return os.path.join(checkpoint_dir, best)
    latest = os.path.join(checkpoint_dir, "latest.pt")
    if os.path.exists(latest):
        return latest
    raise FileNotFoundError(f"no checkpoint found in {checkpoint_dir!r}")


def main(argv=None) -> int:
    """Console-script entry point."""
    cfg = PPOConfig()
    p = argparse.ArgumentParser(
        prog="evaluate", description="Greedy evaluation of a trained 2048 policy"
    )
    p.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="checkpoint file (default: latest in --checkpoint-dir)",
    )
    p.add_argument(
        "--checkpoint-dir",
        type=str,
        default=cfg.checkpoint_dir,
        help=f"checkpoint directory (default: {cfg.checkpoint_dir})",
    )
    p.add_argument(
        "--episodes",
        type=int,
        default=cfg.eval_episodes,
        help=f"greedy episodes to run (default: {cfg.eval_episodes})",
    )
    args = p.parse_args(argv)

    ckpt_path = args.ckpt or latest_checkpoint(args.checkpoint_dir)
    policy, cfg, iteration = load_checkpoint(ckpt_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = policy.to(device)
    res = greedy_eval(policy, cfg, args.episodes, device, seed=cfg.seed)

    print(f"checkpoint: {ckpt_path} (iteration {iteration}, device {device})")
    print(f"greedy evaluation over {res['episodes']} episodes")
    rows = [
        ("mean_score", f"{res['mean_score']:.1f}"),
        ("median_score", f"{res['median_score']:.1f}"),
        ("p10", f"{res['p10']:.1f}"),
        ("p90", f"{res['p90']:.1f}"),
        ("max_score", f"{res['max_score']:.0f}"),
        ("mean_max_tile", f"{res['mean_max_tile']:.0f}"),
        ("win_rate_512", f"{res['win_rate_512']:.1%}"),
        ("win_rate_1024", f"{res['win_rate_1024']:.1%}"),
        ("win_rate_2048", f"{res['win_rate_2048']:.1%}"),
        ("mean_steps", f"{res['mean_steps']:.1f}"),
    ]
    width = max(len(name) for name, _ in rows)
    for name, value in rows:
        print(f"  {name:<{width}}  {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())