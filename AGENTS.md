# AGENTS.md — 项目级指令

维护/迭代本仓库前通读本文件;公开契约变化时同步更新本文件(§8)。

## 1. 项目概览

用 PPO 智能体玩 2048:PyTorch + numpy,tensorboard 记日志,uv 管理依赖;解释器 3.12 由 `.python-version` 固定(`requires-python >= 3.11`)。入口([project.scripts]):`uv run train` / `uv run evaluate` / `uv run play`。src 布局(`src/game2048_rl`),hatchling 构建。`play.py` 为本地浏览器 UI(stdlib,零新依赖);`docs/` 为 GitHub Pages 静态人机 PK 页(TF.js 浏览器内推理);train/evaluate 与 `env.action_mask()` 已集成落地(051d436)——契约以本文件为准,不随进度改写。

## 2. 模块契约

### env.py — `Vectorized2048Env(n_envs, seed=None, board_size=4, spawn_p4=0.1)`

- 属性:`action_dim` → 4;`obs_shape` → `(14, B, B)`;`spawn_count`/`spawn4_count`(诊断计数)。
- `reset(done: np.ndarray | None = None) -> obs (n_envs, 14, B, B) float32`:`done=None` 全部重开;布尔掩码只重开标记位,其余保留盘面与分数。
- `step(actions: (n_envs,) int 0..3) -> (obs, rewards f32, terminals bool, infos)`,`infos = {"score", "max_tile"}`(int64)。
- `set_boards(boards)`:测试/调试接缝,改盘面、不动分数与 RNG。
- `action_mask() -> (n_envs, 4) bool`:每步合法动作掩码;经 `_apply_action` trial-apply 计算,与 `step` 共用同一变换,语义不漂移。

### models.py — `PolicyValueCNN(in_channels=14, n_actions=4, width=32, board_size=4, activation="gelu")`

- `forward(obs (N,14,B,B), action_mask: (N,4) bool | None) -> (logits (N,4), value (N,1))`;logits 是原始 masked logits,log_softmax/softmax 由调用方完成。
- `activation ∈ {"gelu", "relu", "silu"}`(`_act`);`width` 是唯一容量旋钮。

### ppo.py

- `compute_gae(rewards, values, terminals, next_values, gamma, lam) -> (advantages, returns)`,均 `(T, N)`;`next_values` 只作最后一步 bootstrap。
- `RolloutBuffer(num_envs, rollout_steps, obs_shape, n_actions, device)`;`store(t, obs, actions, logprobs, values, rewards, terminals, mask=None)`;`finish(next_values, gamma=None, gae_lambda=None)`(缺省取 `PPOConfig`);`minibatches(size, rng)` 逐块 yield `(obs, actions, logprobs, values, advantages, returns, masks)`;`reset()` 清空布尔存储(terminals→False、masks→全 True),其余槽位由下一轮 `store` 覆写。
- `ppo_loss(logits, values, actions, old_logprobs, old_values, advantages, returns, cfg) -> (loss, stats)`;`stats` 含 pi_loss/v_loss/entropy/clipfrac/approx_kl。
- `apply_update(policy, optimizer, buffer, cfg, device) -> dict`:跑 `cfg.ppo_epochs` 轮,内部以 `policy(obs, masks)` 重评。
- `select_action(policy, obs, action_mask=None, rng=None) -> (actions, logprobs, values)`,`@torch.no_grad`,values 为 `(N,)`。

### config.py — `PPOConfig`(`@dataclass`)

`gamma=0.995, gae_lambda=0.97, clip_coef=0.2, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, lr=2.5e-4, num_envs=64, rollout_steps=512, ppo_epochs=8, minibatch_size=4096, seed=0, eval_episodes=100, checkpoint_dir="checkpoints", log_dir="runs", board_size=4, spawn_p4=0.1, max_tile_value=8192`

### train.py — `run_training(cfg, iterations, device="cpu", width=64, activation="gelu", eval_every=10, resume=None)`

- `run_training(...) -> None`:跑 `iterations` 轮 PPO;rollout→`buffer.finish(next_values)`→`apply_update`→`buffer.reset()`;TensorBoard 写 `cfg.log_dir`(`train/*`、`episode/*`、`eval/*`);每 `eval_every` 轮及收尾做贪心评估并存档;每轮向 stdout 打印一行摘要。每轮顶部按余弦调度设学习率:`_lr_at(cfg, it, total) = cfg.lr·0.5·(1+cos(π·it/(total−1)))`(绝对 `it`,resume 续训沿用同一曲线;无 config 字段/CLI 开关)。`resume=<path>` 时从该 checkpoint 的 iteration 续训(`iterations` 为绝对终点),校验 width/activation/board_size 与存档一致(不符抛 `ValueError`);Adam 状态不持久化,RNG 按 `cfg.seed` 重新播种(观测流从头重播)。
- `save_checkpoint(policy, cfg, iteration, eval_score, checkpoint_dir, width, activation) -> None`:payload 为 `model`(state_dict)/`cfg`(asdict)/`iteration`/`eval_score`/`width`/`activation`;写 `iter_<N>.pt` + `latest.pt`,按 `eval_score` 保留最优 3 个编号档(缺键视为 -inf,平分为新档)。
- `main(argv=None) -> int`:`[project.scripts]` 入口,argparse 封装 `run_training`(`--resume` 透传)。

### evaluate.py — `greedy_eval(policy, cfg, episodes, device, seed=0) -> dict`

- `greedy_eval`(`@torch.no_grad`):`min(episodes, 64)` 条并行 lane 跑贪心(argmax over masked logits),终局 lane 经局部 reset 续跑补齐;结果键 `mean_score` / `median_score` / `p10` / `p90` / `max_score` / `mean_max_tile` / `win_rate_2048` / `win_rate_1024` / `win_rate_512`(终局 max tile 达阈比例)/ `mean_steps` / `episodes`。
- `load_checkpoint(path) -> (policy, cfg, iteration)`:网络形状取自 checkpoint 自身(state_dict shapes + 存档 `activation` + `cfg.board_size`),不用 CLI 缺省。
- `latest_checkpoint(checkpoint_dir) -> str`:最大编号 `iter_<N>.pt`,否则 `latest.pt`;无档 `FileNotFoundError`。
- `main(argv=None) -> int`:`[project.scripts]` 入口;`--ckpt` 缺省取 `latest_checkpoint(cfg.checkpoint_dir)`。

### play.py — 浏览器 UI(stdlib `http.server` + 既有包,零新依赖)

- `PlaySession(policy, seed=0, speed=8.0)`:策略注入式(测试免 checkpoint),单锁守护 env/计分/历史。`state()`;`act(action)`(仅 human;AI 模式或终局 → `PlayError` 409,动作越界 → 400);`set_mode("ai"|"human")`(AI 中途接管不重置);`set_speed(v)`(钳制 1..30);`restart()`(有进展则计入历史);`set_boards(boards)`(测试接缝);`close()`。
- AI 后台线程按 `1/speed` 贪心推进(`policy(obs, mask)[0].argmax`,`no_grad`);终局记录历史、停 ~1.5 s、全量 reset、`episode += 1`。
- `serve(host, port, session) -> ThreadingHTTPServer`(不 serve;测试用 port 0);`PlayHandler` 路由:`GET /`(play.html)、`GET /state`;`POST /act {"action":0..3}`、`POST /mode {"mode"}`、`POST /restart`、`POST /speed {"steps_per_s"}`;错误 `{"error": ...}`(400 校验 / 404 未知路由 / 409 状态冲突)。
- `state` 键:`board`(4×4 值,obs 平面 argmax 解码,复用 `env._VALUES`)/ `score` / `max_tile` / `terminal` / `mode` / `episode` / `steps` / `history`(最近 10 局 `{score, max_tile}`)/ `speed`。
- `main(argv=None) -> int`:`--host --port --ckpt --device --speed`;`--ckpt` 缺省经 `evaluate.latest_checkpoint` 解析;无档 → stderr 报错返回 2。

### docs/ — 静态 TF.js 人机 PK 页(GitHub Pages,浏览器内推理)

- `.nojekyll`:Pages 跳过 Jekyll 过滤,ES module 直出。
- `index.html` + `css/style.css` — 页面骨架与样式:移动端优先(人类盘滑动、矮屏紧凑布局),≥760px 双盘并排;og/twitter 元信息指向 `og.png`。
- `js/app.js` — 页面层:`createRace` 接 `board.js` 视图;方向键/WASD + 人类面板滑动;AI 橡皮筋节奏(间隔 = 200 ms ×(AI 分/人类分)³,钳制 60–1000 ms,两侧分数 +128 平滑;人类终局后回 200 ms)并可快进(每帧 12 ms tick 预算);结算弹层;`localStorage` 存个人最佳;`window.__drive` 测试接缝。
- `js/board.js` — `createBoardView(el).render(board, events, instant=false)`:tile 以 `--r/--c` CSS 变量定位、transform 过渡,每步按权威盘面 settle(幂等);`tileColors(v)` 与战报共用。
- `js/share.js` — 挑战链接 `?s=<score>&m=<maxTile>`(`parseChallenge` 校验,非法 → null)、分享文案、canvas 战报图 1080×1350、Web Share(含文件)否则下载、剪贴板复制。
- `og.html` → `og.png` — 1200×630 社交预览:真实模型以固定种子贪心对局,取峰值块且 ≥4 空格的最后盘面后截图;`?seed=N` 可复现(缺省自种子 1 起取首个 4096 局,现图为种子 5)。
- `js/env.js` — `Game2048`:env.py 不变量的 JS 镜像(14 one-hot 平面、spawn 90/10、同回合不重复合并、动作编码 `0=up…3=left`、float32 obs);`step()` 另返回 `moves`(逐位移块 `{from,to}`,合并两 from 塌一 to)与 `spawn`(新块格),additive,UI 动画用。
- `js/model.js` — 由 `weights.json` 前向:BN 折入卷积(NCHW→HWC 权重重排)+ dense 权重转置;GELU 用 `tf.erf` 精确式;flatten 先 NCHW→行主序 transpose 再 reshape;mask+softmax 留在调用方。
- `js/game.js` — DOM-free 对局核心(env+策略编排):createGame 事件 `{source, action, gain, terminal, moves, spawn}`,createRace 双侧编排;页面层只做渲染。
- `weights.json` — `scripts/export_tfjs.py` 自 `checkpoints/latest.pt` 导出:base64 float32,共 87,109 个 float(w64 的 weights+biases,BN 已折入)。
- `vendor/tf.fesm.min.js` — tfjs 4.22.0 pinned ESM bundle。
- parity 套件:`tests/js/parity_env.mjs`(对 `fixtures/trace.json`,`scripts/record_env_trace.py` 生成);`tests/js/parity_model.mjs`(对 `tests/js/expected.json`,`tests/test_export_tfjs.py` 生成——跑 pytest 会以新随机 fixture 重写它,无意入库就 `git checkout` 还原);`tests/js/smoke_game.mjs` / `smoke_race.mjs`(`js/game.js` 端到端)。

## 3. 不变量(破坏即 bug)

- **掩码↔比值一致**(commit bb9ae5d):入库 `logprobs` 必须来自与更新期重评相同的 masked forward;mask 随样本存入 buffer(`RolloutBuffer.masks`),`apply_update` 重评时原样重放。症状:更新起点 ratio ≢ 1、epoch 0 的 approx_kl ≠ 0。
- **GAE**:terminal 步零 bootstrap(绝不用 `next_values`/`values[t+1]`);`returns = advantages + values`;advantages 在整个 T·N 批上归一化(std + 1e-8);γ/λ 缺省取 `PPOConfig`。
- **env**:14 个 one-hot 值平面 `[0, 2, …, 8192]`,>8192 饱和进顶平面,每格恰一平面热;只在盘面变化时 spawn(`moved`),90% 出 2 / 10% 出 4;合并产生的新块同一回合不再合并;无自动 reset,调用方拿 `terminals` 走 `reset(terminals)` 局部重开;单一 `np.random.Generator` 流 ⇒ 同 `(n_envs, seed, 配置)` + 同动作序列 ⇒ 轨迹逐位一致;动作编码 `0=up / 1=right / 2=down / 3=left`;obs float32。
- **model**:残差跳连是 `act(head_conv_out + stem_out)`;BN 在激活前;policy/value 头是 Flatten 上的普通 Linear;`masked_fill(-inf)` 契约要求每行 ≥1 个 True;`width`/`activation` 之外不加结构参数。

## 4. 编码规范(长期要求)

**控制代码量:能用 3 行解决的不要写成 10 行;代码要精简、高效、优雅。**本文件自身也须遵守此条。

- 热路径一律 numpy/torch 批运算,禁止逐 env 的 Python 循环(env 推进只按列循环,永不按 env 循环);等价处用表达式/推导式替代手工累加。
- 最小充分 API:不加推测性参数、开关、抽象层;不为不可能出现的状态写防御性校验。
- 先复用既有 helper(`_merge_rows`、`_act`、`select_action` …)再造新的;注释只写非显然的不变量,不写机制复述。
- 测试断言行为,不断言接线/回声;优化先测量:一次性 bench,报告数字,再动手。
- 风格:公开 API 带类型标注;配置用 `@dataclass`;魔法数字提为模块级常量;commit 前缀小写:`env:` `models:` `ppo:` `train:` `docs:` `tests:` `web:`。

## 5. 工作流命令

```bash
uv sync
uv run pytest tests/ -q        # 全量必须绿;与别的 agent 并行时先跑窄的:
uv run pytest tests/test_env.py -q
uv run train --num-envs 64 --rollout-steps 64 --iterations 3 --eval-every 2 --eval-episodes 8   # 训练冒烟
uv run evaluate --ckpt checkpoints/latest.pt
for t in tests/js/*.mjs; do node "$t" >/dev/null || echo "FAIL $t"; done   # docs/ 的 JS parity/smoke
```

`runs/`、`checkpoints/` 已 gitignore,永不入库。

## 6. 性能基线(实测;回归判据用同一方法复测再下结论)

- env:~30k env-steps/s @ 8 envs(numpy, 4×4;两次实测 28k/31k)。
- 模型 fwd+bwd+step,batch 4096:CUDA ~1.4–1.6M samples/s(GELU、width=32、25,317 参数;width=64 → 87,493 参数;两次实测 1.43M/1.59M);CPU ~73–78k samples/s(12 线程)。
- `apply_update` 于 64×512 buffer(8 minibatch/update、1 epoch):~29 ms/update ≈ 1.1M samples/s(CUDA)。
- 该尺寸下瓶颈在 env 采样,不在网络。

## 7. 禁止事项

- 无强需求不加新依赖(现有集合已完备);不手改 `uv.lock`。
- 热路径逐 env 循环;入库未 mask 的 logprobs。
- 提交 `runs/`/`checkpoints/`;推测性加宽模型 API 或添加结构旋钮。

## 8. 同步义务

公开签名/契约变化时,同一 commit 内更新:本文件 §2/§3、README「当前状态」行、受影响的测试。