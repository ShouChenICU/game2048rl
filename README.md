# game2048rl

用 PPO(Proximal Policy Optimization)智能体玩 2048:基于 PyTorch,使用 uv 管理依赖。

## 快速开始

```bash
uv sync          # 安装依赖(含 dev 依赖)
uv run train     # 训练
uv run evaluate  # 评估
uv run play      # 试玩
```

## 目录结构

```
src/game2048_rl/
├── __init__.py    # 包入口与版本号
├── config.py      # PPOConfig 超参数
├── env.py         # 向量化 2048 环境(待实现)
├── models.py      # 策略/价值网络(待实现)
├── ppo.py         # RolloutBuffer / GAE(待实现)
├── train.py       # 训练入口
├── evaluate.py    # 评估入口
└── play.py        # 试玩入口
tests/             # pytest 测试
```

日志写入 `runs/`,检查点写入 `checkpoints/`(均已 gitignore)。

## 当前状态

脚手架完成:项目结构、依赖与配置桩已就绪;环境与 PPO 逻辑待实现。
