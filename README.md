<h1 align="center">GAME2048RL</h1>

<p align="center">用 PPO(Proximal Policy Optimization)智能体玩 2048:PyTorch + numpy,uv 管理依赖,贪心评估终局 97% 上 2048。</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-3069c4" alt="python 3.12">
  <img src="https://img.shields.io/badge/uv-managed-7c3aed" alt="uv">
  <img src="https://img.shields.io/badge/pytorch-2.15-ee4c2c" alt="pytorch 2.15">
  <img src="https://img.shields.io/badge/tests-passing-brightgreen" alt="tests passing">
  <img src="https://img.shields.io/badge/wr2048-97%25-blueviolet" alt="wr2048 97%">
</p>

> 项目级指令:[AGENTS.md](AGENTS.md)(维护前必读;契约以它为准)。

## 📊 亮点 / 成绩

| 指标(贪心 200 局,12k 迭代) | 数值 |
|---|---|
| win_rate_2048 | **0.97**(基线 0.81) |
| win_rate_1024 / 512 | 99–100% / 100% |
| mean_score | 61,520–62,928 |
| p90 / max_score | 108k / 169k |
| mean_max_tile | 3773–3855 |

训练预算:64 envs × 512 步/轮 × 12k 轮 ≈ 3.9×10⁷ env steps,约 5 h GPU(单卡、与其他训练并发)。

## 🚀 快速开始

```bash
uv sync          # 安装依赖(含 dev 依赖)
uv run train     # 训练(默认 100 轮; --iterations/--log-dir/--checkpoint-dir 等见 --help)
uv run evaluate  # 贪心评估(--ckpt 缺省取 checkpoints/ 最新编号档; --episodes 局数)
uv run play      # 浏览器 UI → http://localhost:8000(观战/对战,方向键或 WASD)
```

## ⚙️ 配置与训练

最终超参(单变量消融后的收敛点):

| 项 | 值 | 项 | 值 |
|---|---|---|---|
| LR | 2.5e-4,余弦衰减至 ~0 | ppo_epochs | 8 |
| γ / λ | 0.995 / 0.97 | clip / ent / vf | 0.2 / 0.01 / 0.5 |
| max_grad_norm | 0.5 | width | 64(87,493 参数) |
| num_envs × rollout | 64 × 512 | minibatch | 4096 |
| seed / eval_episodes | 0 / 100 | reward scale | 1/1024(入库前缩放) |

余弦调度为 `train.py::_lr_at`(绝对迭代号,全程一条曲线,`--resume` 续训沿用),无 config 字段/CLI 开关。

研究方法:十轮单变量消融,每轮训练后按贪心评估判 keep/discard。第 1 轮 reward scaling(修复值头与分数尺度错配,v_loss 回 O(1))起即入库;第 2–6 轮余弦 LR、epochs 8、γ=0.995、width 48→64 逐级保留并复利(wr2048 0.81→0.97);第 7–10 轮 w80、depth-2 残差、minibatch 2048、vf_coef 1.0 均平或更差,全部弃用 ⇒ 最终配置即第 6 轮。

## 🧠 模型架构

`PolicyValueCNN`(`src/game2048_rl/models.py`):输入 `(N, 14, 4, 4)` one-hot 平面(空格 + 2…8192 各一页,与 `env.py` 对应)。层结构(卷积均 3×3、`padding=1`):

```mermaid
flowchart LR
    obs[obs 14x4x4] --> stem[stem: Conv+BN+act]
    stem --> mid[mid: Conv+BN+act]
    mid --> head[head: Conv+BN]
    head --> add((+))
    stem --> add
    add --> act[act] --> flat[Flatten]
    flat --> pi[policy head]
    flat --> v[value head]
```

1. **stem**:`Conv2d(in_channels, width, 3)` + `BatchNorm2d` + 激活
2. **mid**:`Conv2d(width, width, 3)` + `BatchNorm2d` + 激活
3. **head**:`Conv2d(width, width, 3)` + `BatchNorm2d`(不加激活)
4. **残差跳连**:`h = act(head 输出 + stem 输出)`
5. **策略头 / 价值头**:`Flatten(width×4×4)` → `Linear(n_actions)` / `Linear(1)`

- **动作掩码契约**:`forward(obs, action_mask=None)` 返回原始 logits `(N, n_actions)` 与价值 `(N, 1)`,log_softmax/softmax 由调用方完成;bool 掩码把非法动作置 `-inf`,契约要求每行至少一个 `True`。
- **激活(默认 GELU)**:`"gelu"` / `"relu"` / `"silu"` 零参数开销;GELU 在 4×4 特征图上无死神经元。
- **宽度(容量旋钮)**:实测参数量 `width=32` → 25,317;`48` → 51,797;`64` → 87,493(训练缺省,经 `--width` 或 `run_training(width=...)` 传入)。

## 📁 目录结构

```
src/game2048_rl/   # config / env / models / ppo / train / evaluate / play
tests/             # pytest 测试(70 项)
runs/  checkpoints/  # 日志与检查点(已 gitignore)
```

检查点:每次评估写 `iter_<N>.pt` + `latest.pt`,按 eval 分数保留最优 3 个编号档。缺省评估取**最大编号** `iter_<N>.pt`(无则 `latest.pt`);`checkpoints/` 根槽现为 w64@12k 产物(`iter_10240/11800/11820.pt` + `latest.pt`),历轮研究档在 `ar_r4/`、`ar_r5/`、`ar_r6/`;`--ckpt <path>` 显式指定。

## ✅ 测试与验证

```bash
uv run pytest tests/ -q                  # 70 passed
uv run evaluate --episodes 200           # 缺省档贪心评估
uv run train --num-envs 64 --rollout-steps 64 --iterations 3 --eval-every 2 --eval-episodes 8   # 训练冒烟
```

静态试玩页在 `docs/`(Pages:Settings→Pages→branch main `/docs`);权重经 `uv run python scripts/export_tfjs.py` 重导。

## 📌 当前状态

环境 ✅ / 模型 ✅ / PPO ✅ / 训练与评估 ✅ / play ✅(浏览器 UI:观战 + 对战);终局贪心 200 局:wr2048 0.97、mean_score 61,520–62,928、mean_max_tile 3773–3855(w64,12k 迭代)。

---

<p align="center"><sub>本项目完全由 Qwen4-35B-A3B 模型完成。</sub></p>
