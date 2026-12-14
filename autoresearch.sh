#!/usr/bin/env bash
# Unattended research loop: fresh train run + final-policy greedy eval,
# emitting METRIC lines for the harness to parse.
set -euo pipefail
cd "$(dirname "$0")"

rm -rf runs/ar checkpoints/ar
mkdir -p runs
uv run train \
  --iterations "${AR_ITERS:-12000}" \
  --eval-every 20 \
  --log-dir runs/ar \
  --checkpoint-dir checkpoints/ar \
  > runs/ar_train.log 2>&1

uv run python - <<'PY'
import os

import torch

from game2048_rl.evaluate import greedy_eval, latest_checkpoint, load_checkpoint

episodes = int(os.environ.get("AR_EVAL_EPS", "200"))
policy, cfg, _ = load_checkpoint(latest_checkpoint("checkpoints/ar"))
device = "cuda" if torch.cuda.is_available() else "cpu"
policy = policy.to(device)
res = greedy_eval(policy, cfg, episodes, device, seed=cfg.seed)
print(f"METRIC win_rate_2048={res['win_rate_2048']}")
print(f"METRIC mean_score={res['mean_score']}")
print(f"METRIC win_rate_1024={res['win_rate_1024']}")
print(f"METRIC mean_max_tile={res['mean_max_tile']}")
PY

exit 0