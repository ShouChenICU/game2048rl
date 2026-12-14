# game2048rl

用 PPO(Proximal Policy Optimization)智能体玩 2048:基于 PyTorch,使用 uv 管理依赖。

> 项目级指令:[AGENTS.md](AGENTS.md)(维护前必读)。

## 快速开始

```bash
uv sync          # 安装依赖(含 dev 依赖)
uv run train     # 训练
uv run evaluate  # 评估
uv run play      # 浏览器 UI → http://localhost:8000(观战/对战,方向键或 WASD)
```

## 训练与评估

```bash
# 训练:默认 100 次迭代,64 并行环境 × 每轮 512 步;每 10 轮贪心评估并存档
uv run train --iterations 100 --num-envs 64 --rollout-steps 512 \
    --log-dir runs --checkpoint-dir checkpoints
# 其余可调项见 --help:--seed / --width / --activation / --eval-every / --device 等;--resume <ckpt> 从存档续训(--iterations 为绝对终点)

# 评估:贪心(argmax)策略;--ckpt 缺省取 checkpoints/ 中最新存档
uv run evaluate --ckpt checkpoints/latest.pt --episodes 100
```

检查点为 `latest.pt` + 按 eval 分数保留最优 3 个 `iter_<N>.pt`(含模型、配置与网络超参);训练日志写 TensorBoard(`uv run tensorboard --logdir runs`)。

## 目录结构

```
src/game2048_rl/
├── __init__.py    # 包入口与版本号
├── config.py      # PPOConfig 超参数
├── env.py         # 向量化 2048 环境
├── models.py      # 策略/价值网络(PolicyValueCNN)
├── ppo.py         # RolloutBuffer / GAE / PPO 更新
├── train.py       # 训练入口
├── evaluate.py    # 评估入口
└── play.py        # 试玩入口
tests/             # pytest 测试
```

日志写入 `runs/`,检查点写入 `checkpoints/`(均已 gitignore)。

## 模型架构

`PolicyValueCNN`(`src/game2048_rl/models.py`):轻量级策略/价值 CNN,输入为 `(N, 14, 4, 4)` 的 one-hot 平面编码(14 = 空格子 + 2…8192 各一页,与 `env.py` 对应)。

层结构(卷积均为 3×3、`padding=1`):

1. **stem**:`Conv2d(in_channels, width, 3)` + `BatchNorm2d` + 激活
2. **mid**:`Conv2d(width, width, 3)` + `BatchNorm2d` + 激活
3. **head**:`Conv2d(width, width, 3)` + `BatchNorm2d`(不加激活)
4. **残差跳连**:`h = act(head 输出 + stem 输出)`
5. **策略头**:`Flatten(width×4×4)` → `Linear(n_actions)`
6. **价值头**:`Flatten(...)` → `Linear(1)`

- **激活(默认 GELU)**:构造参数 `activation` 可选 `"gelu"` / `"relu"` / `"silu"`。默认 GELU:平滑、在 4×4 特征图上没有死神经元、零参数开销;SiLU 是等参数的备选。
- **宽度(容量旋钮)**:`width` 是唯一决定参数量的旋钮。实测参数量:`width=32` → 25,317;`width=48` → 51,797(默认);`width=64` → 87,493,容量不够时再调高。
- **动作掩码契约**:`forward(obs, action_mask=None)` 返回原始 logits `(N, n_actions)` 与价值 `(N, 1)`,log_softmax/softmax 由调用方完成;传入 `(N, n_actions)` 的 bool `action_mask` 时,非法动作 logit 置 `-inf`,契约要求每行至少一个 `True`。

## 当前状态

环境 ✅ / 模型 ✅ / PPO ✅ / 训练与评估 ✅（冒烟通过）/ play ✅（浏览器 UI:观战 + 对战）
