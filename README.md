# RL Topology Optimization: Static Scaling & RGCR

面向连续控制深度强化学习（PPO / MuJoCo）的神经网络稀疏拓扑实证研究，以及原创动态拓扑演化算法 **RGCR（Reward-Gated Gradient Coherence Rewiring，回报门控梯度相干重组）** 的开源实现。

---

## Overview & Key Findings

传统深度强化学习通常在训练前固定全连接 MLP，仅更新权重参数。本项目围绕**“稀疏拓扑的尺度效应”**与**“能否利用奖励反馈动态优化网络连接”**开展系统实验，在 `HalfCheetah-v5`、`Hopper-v5` 和 `Walker2d-v5` 上完成了 **210 次 1M 步真实训练**（全部实验固定 5 个随机种子，网络规模覆盖 `1.8K–1.20M` 参数）：

- **“宽而稀疏”显著优于“窄而稠密”**：在有效连接数严格匹配（`~212K–216K`）的对照中，将 `H=320` 全连接（`1739.5 ± 315.4`）拉宽至 `H=768` 的 18% 稀疏网络后，`HalfCheetah-v5` 终值分别提升 **+84.6%**（Modular `3211.4 ± 828.2`）和 **+122.2%**（Random Sparse `3865.4 ± 1506.7`）。
- **尺度反转与双峰步态**：小尺度 `H=24` 下 `Random Sparse` 出现零度断层神经元，`Modular` 领先 `+69.8%`；但在 `H=768` 极稀疏（5%）下，`Random Sparse`（`3937.4 ± 971.1`，100% 达标）反超边界僵硬的 `Modular`（`2775.1 ± 1616.7`）。`HalfCheetah-v5` 的高方差本质上是“慢爬 vs 奔跑”双峰局部最优分化。
- **RGCR 压制塌缩，触发时机决定成败**：固定 20% 密度的周期性 `RGCR` 优于稠密、静态稀疏与幅值重连基线，后期塌缩仅 `5.0`；进一步改为**性能停滞触发**后，累计边扰动骤降 **11.1 倍**（`861.8K → 77.4K`），回报从 `3411.1` 提升至 **`3870.4 ± 1341.3`**。
- **学出的枢纽掩码具有强跨任务泛化能力**：将 `HalfCheetah-v5` 上 `RGCR` 演化出的 20% 掩码**丢弃原权重、重新初始化并冻结**，迁往 `Walker2d-v5` 取得 **`4328.1 ± 282.7`**（100% 达标，方差降 `64.3%–72.1%`）；迁往 `1.5× 重力 HalfCheetah` 取得 **`3936.5 ± 421.0`**（100% 达标，方差降 `57.8%–72.6%`）。

<p align="center">
  <img src="report/figures/exp1_scale_vs_perf.png" width="49%" alt="Parameter scaling and iso-parameter view" />
  <img src="report/figures/exp4d_transfer.png" width="49%" alt="Cross-task and physics-shift transfer" />
</p>

---

## Method: RGCR

网络采用 Actor 与 Critic 相互独立的 3 隐藏层 `tanh` MLP（$d_{\text{in}} \to H \to H \to H \to d_{\text{out}}$），每层由权重 $W$ 与二值掩码 $M \in \{0,1\}^{d_{\text{out}} \times d_{\text{in}}}$ 共同定义 $y = (W \odot M)x + b$。

- **公平控制与初始化**：采用 `keep_io_dense` 保持低维输入/输出层稠密，将稀疏预算精确分配到内部隐藏层；正交初始化后按输出行有效入度 $k_i = \sum_j M_{ij}$ 执行 **Mask-Aware 方差保持缩放** $W_{ij} \leftarrow M_{ij} W_{ij} \sqrt{d_{\text{in}} / \max(k_i, 1)}$。
- **回报门控因子**：基于近期训练回报相对于指数滑动基线的标准化偏离计算平滑门控 $\omega_t = \sigma(\kappa \cdot \operatorname{clip}((R_t - \bar{R}_t)/(\sigma_{R,t} + \epsilon), -6, 6)) \in (0, 1)$，策略上升期充分记账，塌缩期压低噪声污染。
- **梯度方向相干度**：通过轻量反向钩子提取最后一个 PPO epoch 的虚拟梯度 $g_{ij}^{(t)} = \partial \mathcal{L} / \partial (W_{ij} M_{ij})$（失活边真实梯度严格为 `0`），维护门控动量与能量：
  $$m_{ij}^{(t)} = \beta m_{ij}^{(t-1)} + (1-\beta)\omega_t g_{ij}^{(t)}, \quad v_{ij}^{(t)} = \beta v_{ij}^{(t-1)} + (1-\beta)\omega_t |g_{ij}^{(t)}|, \quad c_{ij}^{(t)} = \frac{|m_{ij}^{(t)}|}{v_{ij}^{(t)} + \epsilon} \in [0, 1]$$
- **剪枝与连接复活**：剪枝采用无量纲评分 $I^{\text{prune}}_{ij} = (|w_{ij}|/\overline{|w|}_{\text{active}})^{\alpha}(c_{ij}+\delta)^{1-\alpha}$ 并强制每行保留至少 1 条活跃边防断网；失活边复活优先选择 $I^{\text{grow}}_{ij} = |m_{ij}^{(t)}| \cdot c_{ij}^{(t)}$ 最高的连接，新边权重置 `0.0` 并清空对应 Adam 一二阶动量与统计量。

<p align="center">
  <img src="report/figures/exp2_density_and_coherence.png" width="88%" alt="Density and gradient coherence trajectory" />
</p>

---

## Experiments & Main Results

所有实验均使用统一 PPO 配置（`1,000,000` 环境步，每 `50,000` 步做 10 次确定性评估，`n_seeds = 5`）。实验矩阵共 **210 Runs**：Exp 1 静态基准与规模对照（120）、Exp 2 RGCR 与动态基线对比（40）、Exp 3 RGCR 定向消融（20）、Exp 4 演化触发调度与跨任务/重力迁移（30）。

### 1. 静态拓扑、规模与同参数对照（Exp 1，`HalfCheetah-v5`）

| Setting | `H` | Density | Active Edges (Actor) | Final Return | Reach Rate | Steps to Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense | 24 | 100% | 1,704 | 1563.2 ± 109.4 | 0% | — |
| Random Sparse | 24 | 20% | 341 | 1353.1 ± 363.8 | 0% | — |
| Modular | 24 | 20% | 341 | **2297.4 ± 936.3** | 40% | 677K |
| Dense (Iso-Param base) | 320 | 100% | 212,160 | 1739.5 ± 315.4 | 20% | 852K |
| Modular (Iso-Param) | 768 | 18% | 215,516 | 3211.4 ± 828.2 | 80% | 413K |
| Random Sparse (Iso-Param) | 768 | 18% | 215,516 | 3865.4 ± 1506.7 | 80% | **401K** |
| Dense | 768 | 100% | 1,197,312 | 2586.7 ± 1574.1 | 40% | 551K |
| Modular | 768 | 20% | 239,462 | 2531.4 ± 1376.5 | 40% | 650K |
| Random Sparse | 768 | 20% | 239,462 | 3159.5 ± 1548.8 | 60% | 501K |
| Random Sparse | 768 | 5% | 59,866 | **3937.4 ± 971.1** | **100%** | 481K |

在 `Hopper-v5`（`H=768`）上，Dense 为 `1400.9 ± 634.0`，Modular 20% 为 `2134.5 ± 1051.2`，Random Sparse 20% 为 `2304.0 ± 1073.9`；在 `Walker2d-v5`（`H=768`）上依次为 `3395.8 ± 791.9`、`3658.4 ± 1013.1` 与 `3812.0 ± 797.0`。完整 24 组数据见 `data/processed/exp1_summary.csv`。

### 2. 动态拓扑优化对比（Exp 2，`H=768`）

| Env | Method | Density | Final Return | Best − Final | Reach Rate | Steps |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| HalfCheetah-v5 | `static_dense_100%` | 100% | 2586.7 ± 1574.1 | 112.7 | 40% | 551K |
| HalfCheetah-v5 | `static_random_sparse_20%` | 20% | 3159.5 ± 1548.8 | 291.1 | 60% | 501K |
| HalfCheetah-v5 | `mag_rewire_20` | 20% | 3335.9 ± 1587.0 | **0.5** | 60% | 401K |
| HalfCheetah-v5 | `random_rewire_20` | 20% | **4396.4 ± 763.3** | 153.1 | **100%** | 461K |
| HalfCheetah-v5 | `rgcr_fixed_20` | 20% | 3411.1 ± 1677.4 | **5.0** | 60% | **367K** |
| HalfCheetah-v5 | `rgcr_gradual_100to20` | 21.2% | 2161.1 ± 1094.9 | **0.0** | 20% | 350K |
| HalfCheetah-v5 | `rgcr_fixed_05` | 5% | 2206.5 ± 1008.3 | 25.0 | 20% | 600K |
| Hopper-v5 | `static_dense_100%` | 100% | 1400.9 ± 634.0 | 768.4 | 60% | 335K |
| Hopper-v5 | `mag_rewire_20` | 20% | 2124.6 ± 1060.0 | 934.7 | 100% | 301K |
| Hopper-v5 | `random_rewire_20` | 20% | **2365.3 ± 853.7** | **720.6** | 80% | 676K |
| Hopper-v5 | `rgcr_fixed_20` | 20% | 1701.4 ± 1124.7 | 1065.8 | 80% | **288K** |

### 3. RGCR 定向消融（Exp 3，`HalfCheetah-v5`, `H=768`）

| Variant | Change vs Ref | Final Return | Best − Final | Reach Rate |
| :--- | :--- | :---: | :---: | :---: |
| `rgcr_gradual_100to20` | Ref (gradual 100→20%) | 2161.1 ± 1094.9 | 0.0 | 20% |
| `rgcr_gradual_no_rewire` | Remove regrowth (prune-only) | 1977.7 ± 1235.0 | 137.1 | 20% |
| `rgcr_fixed_20` | Ref (periodic 20%) | 3411.1 ± 1677.4 | **5.0** | 60% |
| `rgcr_no_reward_gate` | $\omega_t \equiv 1$ | **3714.9 ± 1377.2** | 205.6 | **80%** |
| `rgcr_no_coherence_prune` | $\alpha = 1.0$ (mag prune) | 3704.6 ± 1175.5 | 49.4 | **80%** |
| `rgcr_actor_only` | Keep Critic static 20% | 3646.3 ± 1401.9 | 75.6 | **80%** |

### 4. 演化触发策略与跨任务/重力迁移（Exp 4，`H=768`）

| Track | Env | Variant | Churn (Edges) | Final Return | Best − Final | Reach Rate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Trigger | HalfCheetah-v5 | `periodic` (Exp 2 ref) | 861.8K | 3411.1 ± 1677.4 | **5.0** | 60% |
| Trigger | HalfCheetah-v5 | `exp4c_age_protected` | 861.8K | 3450.7 ± 1712.5 | 11.1 | 60% |
| Trigger | HalfCheetah-v5 | `exp4c_perf_triggered` | **77.4K** | **3870.4 ± 1341.3** | 9.0 | **80%** |
| Transfer | Walker2d-v5 | `static_random_sparse_20%` (scratch) | 0 | 3812.0 ± 797.0 | 486.0 | 100% |
| Transfer | Walker2d-v5 | `exp4d_walker_transfer` (Cheetah mask) | 0 (frozen) | **4328.1 ± 282.7** | **126.5** | **100%** |
| Shift | Cheetah 1.5g | `exp4d_g15_dense` | 0 | 2497.1 ± 998.3 | 31.5 | 40% |
| Shift | Cheetah 1.5g | `exp4d_g15_random_20` | 0 | 2997.6 ± 1535.8 | 28.4 | 40% |
| Shift | Cheetah 1.5g | `exp4d_g15_transfer` (Cheetah mask) | 0 (frozen) | **3936.5 ± 421.0** | **0.7** | **100%** |

---

## Current Discussion

- **探索与稳态的权衡**：`exp2_density_and_coherence.png` 显示每次周期重组后平均相干度瞬间跳升（`0.24 → 0.33`），随即因非平稳策略漂移回落。这解释了为何高频 `random_rewire_20` 在双峰任务 `HalfCheetah-v5` 中借助“结构级探索噪声”拿到最高分（`4396.4`），而高频贪心 `RGCR` 容易锁死当前步态。去门控或去相干剪枝虽抬高均值约 300 分，却让塌缩放大 `10×–41×`；改用 `perf_triggered` 后以 1/11 的边扰动即可提升至 `3870.4`，说明**只在停滞时触发演化**更契合非平稳 RL。
- **Actor–Critic 结构不对称性**：仅演化 Actor（`rgcr_actor_only`）优于双网同步演化（`3646.3` vs `3411.1`，达标率 `80%` vs `60%`），频繁扰动价值网络拓扑会降低优势估计的稳定性。
- **容量安全垫与任务边界**：从 100% 大幅渐进剪枝（`2161.1`）会破坏早期表征；5% 极限稀疏下冗余过低（`2206.5`），贪心删边容易切断跨维弱连接。`Hopper-v5` 的后期塌缩主要源于 PPO 优化层面的策略悬崖，单靠拓扑演化难以根治。
- **枢纽结构先验与硬件壁垒**：拓扑演化快照（`exp2_topology_evolution_viz.png`）中未形成对角块，而是自发涌现出水平高入度特征枢纽（`intra_module_frac ≈ 0.125`），这与其强跨任务迁移表现一致。工程上，PyTorch 二值掩码仅实现逻辑稀疏，理论 FLOPs 降低 `80%–95%` 但 GPU 仍执行稠密 GEMM，实测墙钟耗时未加速。
- **后续方向**：组合验证 `Actor-Only + perf_triggered + 混合复活策略`（兼顾相干稳态与随机探索）；引入 GPU 原生支持的 `2:4` 半结构化稀疏内核以兑现物理加速；探索异构观测/动作维度下的枢纽先验迁移。

---

## Repository Structure

```text
rl-topology-opt/
├── configs/
│   ├── exp1/          # base_ppo.yaml & static topology matrix
│   ├── exp2/          # RGCR vs dynamic baselines matrix
│   ├── exp3/          # RGCR ablation matrix
│   └── exp4/          # Evolution schedules (dir_c) & transfer (dir_d)
├── src/
│   ├── envs/          # MuJoCo wrappers, obs norm sync, physics perturbation
│   ├── agents/        # Vectorized PPO implementation
│   ├── topology/      # Static mask generators, MaskedLinear, TopologyMLP
│   ├── evolution/     # TopologyEvolver base & RGCR/baseline evolvers
│   └── analysis/      # Multi-seed aggregation & plotting
├── scripts/           # train.py, run_exp1.py, run_matrix.py, analyze_*.py, smoke_test*.py
├── notebooks/         # Colab execution notebooks (exp1, exp234)
├── data/processed/    # Aggregated CSV tables used in results & figures
└── report/figures/    # Generated PNG figures
```

---

## Quick Start & Reproduction

### Install

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
```

### Smoke Tests

```bash
python scripts/smoke_test.py
python scripts/smoke_test_exp2.py
```

### Run Experiments

```bash
# Experiment 1: static topology scaling & 1M benchmarks
python scripts/run_exp1.py --phase all --max-workers 8 --threads-per-worker 1 --skip-existing
python scripts/analyze_exp1.py --raw-dir data/raw/exp1 --processed-dir data/processed --fig-dir report/figures

# Experiments 2–4: RGCR, ablations, trigger schedules & transfer
# (Run exp2 before exp4 since dir_d loads exp2 HalfCheetah masks)
python scripts/run_matrix.py --matrix configs/exp2/matrix.yaml --max-workers 8 --threads-per-worker 1 --skip-existing
python scripts/run_matrix.py --matrix configs/exp3/matrix.yaml --max-workers 8 --threads-per-worker 1 --skip-existing
python scripts/run_matrix.py --matrix configs/exp4/matrix.yaml --max-workers 8 --threads-per-worker 1 --skip-existing
python scripts/analyze_exp234.py --raw-root data/raw --processed-dir data/processed --fig-dir report/figures
```

### Key Hyperparameters

- **PPO** (`configs/exp1/base_ppo.yaml`): `num_envs=16`, `num_steps=128`, `num_minibatches=8`, `update_epochs=10`, `lr=3e-4` (linear anneal), `gamma=0.99`, `gae_lambda=0.95`, `clip_coef=0.2`, `total_timesteps=1_000_000`, `eval_interval=50_000`, `seeds=[0,1,2,3,4]`.
- **RGCR** (`src/evolution/rgcr.py`): `alpha=0.5`, `beta=0.9`, `gate_kappa=1.5`, `coherence_eps=0.05`, `prune_frac=0.20` (cosine decay), `interval_updates=20`, `warmup_steps=100_000`, `end_step=850_000`; `dir_c`: `perf_patience=2`, `min_cooldown_updates=15`, `min_age_updates=40`.

---

## Contact

- Email: `kevinpan998@gmail.com`
