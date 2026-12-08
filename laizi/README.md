# 二人癞子麻将 (`mahjong_laizi`) Mortal-Policy 训练与评测指南

本模块将 `~/RLCard-mahjong` 中的二人癞子麻将（`mahjong_laizi`）迁移至 `Mortal-Policy` 策略优化框架，并适配 `~/suphx/laizi_data` 离线对局数据。

## 目录说明

- `laizi/game/`：自包含的二人癞子麻将规则引擎（28 种牌、36 维 Mortal 紧凑动作空间与罕见多杠两步选择状态机，支持庄闲轮换、定缺、碰、直杠/暗杠/巴杠、抢杠胡、过手胡、过手杠、查大叫、呼叫转移）。
- `laizi/state_encoder.py`：离线回放与在线对局严格共享的 `(169, 28)` 状态编码器与 6 倍花色对称置换增强。
- `laizi/model.py`：1D ResNet + `GroupNorm` + `Mish` + `ChannelAttention` (`Brain`) + 掩码策略头 (`CategoricalPolicy`) + 状态价值头 (`ValueHead`)。
- `laizi/dataset.py`：支持 `~/suphx/laizi_data/*.json`（`exchange_mode = 'post' | 'filter'`）与在线 `.npz` 轨迹流的多进程加载器。
- `laizi/arena.py` / `laizi/player.py`：批量并行 GPU 推理与同牌山庄闲镜像 1v1 竞技场（Duplicate Deals）。
- `laizi/train_offline_phase1.py`：阶段一离线预训练（支持 `awr_value`、`awr_return`、`bc`）。
- `laizi/train_online.py`：阶段二在线强化学习（Dual-Clip PPO + 重要性采样 + 同牌山基线优势；默认单进程采样，亦支持 `server.py` + `client.py` 分布式模式）。
- `laizi/one_vs_one.py`：模型 1v1 同牌山镜像对战评测。
- `laizi/bot.py`：独立模型推理封装与 JSON 行协议 CLI。

## 快速运行

配置文件默认读取 `laizi/config.toml`（也可通过环境变量 `LAIZI_CFG=/path/to/config.toml` 指定）。

### 1. 运行自动化测试验证

```bash
/usr/bin/python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 阶段一：离线预训练（Offline Phase 1）

默认读取 `/root/suphx/laizi_data/*.json`（`exchange_mode = 'post'` 利用全部约 16.2 万局）：

```bash
/usr/bin/python3 -m laizi.train_offline_phase1
```

### 3. 阶段二：在线自博弈强化学习（Online Phase 2）

加载阶段一保存的权重进行同牌山庄闲镜像自博弈与 Dual-Clip PPO 优化：

```bash
# 单机单进程自博弈模式（默认 in_process = true）
/usr/bin/python3 -m laizi.train_online

# 若使用多进程/多机异步采样（在 config.toml 中设置 [online] in_process = false）：
/usr/bin/python3 -m laizi.server
/usr/bin/python3 -m laizi.client
/usr/bin/python3 -m laizi.train_online
```

### 4. 1v1 同牌山镜像评测与推理

```bash
# 运行 1v1 镜像基准测试
/usr/bin/python3 -m laizi.one_vs_one

# 启动 TensorBoard 查看训练与对战指标
tensorboard --logdir runs/laizi
```
