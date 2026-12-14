"""Hyperparameters for PPO training."""

from dataclasses import dataclass


@dataclass
class PPOConfig:
    """PPO hyperparameters and 2048 environment settings."""

    # --- PPO ---
    gamma: float = 0.995  # discount factor for future rewards
    gae_lambda: float = 0.97  # GAE advantage-estimation trace parameter
    clip_coef: float = 0.2  # probability-ratio clipping threshold
    ent_coef: float = 0.01  # entropy bonus coefficient (exploration)
    vf_coef: float = 0.5  # value-function loss coefficient
    max_grad_norm: float = 0.5  # gradient clipping threshold
    lr: float = 2.5e-4  # Adam learning rate
    num_envs: int = 64  # number of parallel environments
    rollout_steps: int = 512  # steps collected per env before each update
    ppo_epochs: int = 8  # optimization passes per rollout batch
    minibatch_size: int = 4096  # samples per SGD minibatch
    seed: int = 0  # global RNG seed

    # --- Evaluation / IO ---
    eval_episodes: int = 100  # episodes per evaluation run
    checkpoint_dir: str = "checkpoints"  # where checkpoints are saved
    log_dir: str = "runs"  # tensorboard log directory

    # --- 2048 environment ---
    board_size: int = 4  # board is board_size x board_size
    spawn_p4: float = 0.1  # probability a spawn tile is a 4 (else 2)
    max_tile_value: int = 8192  # tile value treated as the win condition
