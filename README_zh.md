<div align="center">

# FPO++ 灵巧操作与流匹配强化学习：单卡复现、理论诊断、Sim2Real 与测试时计算扩展

**[English](README.md)** | **简体中文**

[![Flow Matching](https://img.shields.io/badge/生成式策略-Flow_Matching_ODE-0284C7)](#)
[![Online RL](https://img.shields.io/badge/在线微调-Online_RL_(FPO++)-059669)](#)
[![Dexterous Hands](https://img.shields.io/badge/双臂灵巧手-24--DoF_Inspire_Hands-7C3AED)](#)
[![Sim2Real](https://img.shields.io/badge/Sim2Real-延迟对齐_%2B_多视角遮挡恢复-D97706)](#)
[![Test-Time Scaling](https://img.shields.io/badge/测试时扩展-Best--of--N_Q--Critic-2563EB)](#)
[![Hardware](https://img.shields.io/badge/算力验证-单卡_RTX_4090_(24GB)-334155)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**完整英文技术报告 (FINAL_REPORT)**](docs/FINAL_REPORT.md) · [**源码与算法映射**](docs/REPO_ARCHITECTURE.md) · [**硬件剖析与环境部署**](docs/ENVIRONMENT.md) · [**复现命令手册**](docs/EXPERIMENTS.md)

</div>

---

> **一句话项目定位**：在不修改上游 [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control)（commit `8f460e4`）任何一行源码的前提下，基于**单张消费级 RTX 4090 (24 GB)** 完成最新流匹配强化学习算法 [**FPO++** (*Flow Policy Gradients for Robot Control*, arXiv:2602.02481)](https://arxiv.org/abs/2602.02481) 在 **24-DoF 双臂 Inspire 多指灵巧手**（`TwoArmBoxCleanup`）与 **14-DoF 亚毫米级双臂穿针**（`TwoArmThreading`）上的像素级复现，并系统推进了 **流策略信赖域优化理论（Propositions 1 & 2）**、**Sim2Real 闭环延迟对齐与多视角遮挡恢复**、**动作块级 $Q$-Critic 测试时扩展（Best-of-$N$）** 以及 **24-DoF 灵巧手运动学协同模（Synergy PCA）解析** 四大研究扩展。

---

## 核心实验结论总览（Executive Summary）

| 研究模块 | 任务与本体配置 | 核心量化实测指标 | 核心科学发现与工程贡献 |
| :--- | :--- | :--- | :--- |
| **Phase B**<br>单卡灵巧手基线复现 | `TwoArmBoxCleanup`<br>*(24-DoF 双臂 Inspire 灵巧手 + 3×84×84 ViT)* | `480k–960k` 步达 **98.3%–100.0%** Zero SR、**88.3%** Random SR *(由 RL 初始 25% / BC 74% 跃升)* | 推导并验证 `15×3200, mb24/ga3` 数学等价梯度累积配置，峰值显存压至 **16.7 GiB**（解决官方 30 环境 `21.14 GiB` EGL 爆显存问题），像素级对齐原论文 Figure 5。 |
| **Track 1**<br>主基准复现、ASPO 机理诊断与形式化定理 | `TwoArmThreading`<br>*(14-DoF 双臂穿针，`0 → 7.20M`，统一 **2,800** 回合评测)* | **`FPO++` 92.5% Zero / 52.5% Rand** vs. `Vanilla FPO` **68.0% / 34.0%** ($+24.5\%, z=6.4\sigma$)；<br>`ASPO @ 2.40M`: **45.0% / 16.0%** vs. `FPO++` `50.5% / 25.0%` | 揭示 **“先快后崩”双幕稳定性权衡** 与 **ASPO 梯度悖论**（原始梯度范数大 `2.14×`，距 BC 参数漂移却少 `30%`）；给出与 `aspo_diag.jsonl` 逐项对齐的 **Propositions 1 & 2**（MSE 重尾方差放大 `9.8×`；$O(1/\epsilon_{\text{spo}})$ 二次势阱拉回与 `6.1×` $g_-$ 梯度饥饿）。 |
| **Track 2 & 2B**<br>Sim2Real 14 工况诊断、零训练延迟对齐与 DR 恢复 | `TwoArmBoxCleanup`<br>*(物理/电机刚度滞后/延迟/本体噪声/多视角遮挡，**2,900+** 回合)* | **100 ms 零训练延迟对齐：** `58.0% →` **`98.0%`** (`+40.0%`，对比 BC `74% → 48%`)；<br>**15-Iter DR + 相机 Dropout 微调：** 主视角遮挡 `14.0% →` **`80.0%`** (**5.7×**, $z=8.7\sigma$)，标称保持 **`98.0%`** | 揭示 **物理 vs. 视觉鲁棒性解耦**；提出 **基于 RL 单峰流形的零训练动作块边界延迟对齐**，并验证 **冻结 ViT 下的多视角特征融合恢复**（低摩擦 `100%`、本体噪声 `98%`、电机滞后 `90%`）及 `100%` 全黑盲操的诚实能力边界。 |
| **Track 3A & 3B**<br>动作块级 $Q$-Critic 测试时计算扩展 | `BoxCleanup` 冻结 BC (`H=8`) & `Threading` 冻结 Vanilla FPO (`H=16`) | `BoxCleanup`: `41.2% →` **`72.5%` (`N=32`)** 超越 `zero_sampling` (`67.5%`，仅 **`+1.0 ms`**)；<br>`Threading`: `37.0% →` **`74.0%` (`σ=0.25, N=32, LCB`)** 超越 `zero_sampling` (`70.0%`，**`+2.5 ms`**) | 设计双流平衡融合 `TwoStreamQCritic`（防止 31k 维视觉淹没动作梯度，控制频率达 `985–1,880 Hz`）；实证 **Goodhart 过优化悬崖**（`N=64/128` 跌回 `51.2%`）、长程稀疏奖励 **单步 IQL 坍缩**，并通过 **低温流采样（`σ=0.25`）+ 全量数据 LCB 集成** 在配对评测中实现 **5/5 全胜**。 |
| **Track 4**<br>24-DoF 灵巧手运动学审计与姿态协同 PCA | `TwoArmBoxCleanup`<br>*(50 组配对轨迹 + 同状态反事实查询，**0 额外训练**)* | **双臂反相滞后模 `PC2 (R−L)` 被压制 `7.5×`**（动作 `14.3% → 1.9%`；物理 `qpos` `10.9% → 2.1%`）；提拉期手指修正翻倍（**`+97%`**），手腕下潜深 `6.1 cm`、握持紧 `+32%` | 完成 MuJoCo 底层四连杆与正反向关节索引审计 + 同状态反事实策略偏移分解 + Santello 姿态协同模 PCA，从底层运动学解释了 FPO++ 为何在零域随机化下涌现出 `+60%–74%` 的大质量与低刚度抗扰性。 |

---

## 核心图表展示（首屏精选）

> *注：仓库内全部 11 张矢量图均采用纯 Python 标准库生成并通过严格 XML 校验，保持顶会纯英文排版以确保 GitHub 跨平台字体渲染零错位。*

### 1. 闭环 Sim2Real 诊断、零训练延迟对齐与 15-Iter 多视角遮挡恢复（Track 2B）

<p align="center">
  <img src="results/track2b_sim2real_after_ft/figures/fig2_sim2real_before_after_comparison.svg" width="100%" alt="Track 2B Sim2Real Before-vs-After Recovery"/>
</p>
<p align="center">
  <img src="results/track2b_sim2real_after_ft/figures/fig1_sim2real_architecture_pipeline.svg" width="100%" alt="Track 2B Sim2Real System Architecture"/>
</p>

- **双路缓解闭环（Two-Prong Mitigation）**：
  - **Prong A（零训练动作块边界延迟对齐，0 GPU 成本）**：在 `100 ms`（观测 1 步 + 执行 1 步 @ 20 Hz）闭环通信延迟下，`H=16` 的标称 `FPO++` 从 `100%` 跌至 `58.0%`。利用 RL 微调后动作块流形的**平滑单峰性（Unimodality）**，在运动重规划边界（$t>0$）丢弃过期前缀 $a_{0:\delta-1}$、直接派发相位对齐切片 $a_{\delta:16}$，**零训练即时恢复至 `98.0% ±2.0%`**（$z=5.4\sigma$）；反观多峰分布的 `Base BC` 采用同样移位反而从 `74%` 暴跌至 `48%`（分支跳变失稳）。
  - **Prong B（15-Iter 复合 DR + 多视角相机 Dropout 微调，冻结 ViT）**：从 `960k` 断点续训仅 `+15` 轮（`960k → 1.68M`），在 **100% 冻结视觉编码器** 的条件下驱动下游流网络融合双腕相机与未遮挡边缘视觉特征，将 Track 2 最大痛点 `occlude_agentview_24px` 从 **`14.0%` 提升至 `80.0%`（`+66.0%`, `5.7×`）**，同时保持 `98.0%` 标称成功率。

---

### 2. 流匹配策略梯度理论与 ASPO 梯度悖论诊断（Track 1 — Propositions 1 & 2）

<p align="center">
  <img src="results/track1_figures/fig2_aspo_mechanism_diagnosis.svg" width="100%" alt="Track 1 ASPO Mechanism Diagnosis"/>
</p>

- **Proposition 1（逐样本 Huber 比率 vs. 逐动作 MSE 比率）**：`Vanilla FPO` 在指数映射前对 $M=8$ 个流时间步求均值（Jensen 不等式稀释并耦合跨时间步信赖域，`pos/neg_clip_frac` 高达 `90.6% / 91.7%`），叠加平方误差无界影响函数导致比率标准差暴涨 **`9.8×`**（`0.1511` vs `0.0154`，极值 `10.456`），造就前期快冲（`2.40M` 达 `73.0%`）、后期震荡倒退（`7.20M` 跌至 `68.0%`）；而 `FPO++` 通过逐样本独立裁剪与有界 Huber 影响函数将裁剪前梯度范数压低 `4.0–5.5×`，单调攀升至 **`92.5%` Zero / `52.5%` Random SR**。
- **Proposition 2（预训练 BC 流形上的 ASPO 二次势阱钉扎与负优势梯度饥饿）**：即便在上游 commit `8f460e4` 修复广播 bug 后，仅改 1 个参数（`--trust_region_mode aspo`）的 ASPO 在 $\epsilon_{\text{spo}}=0.01$ 下对 $A \le 0$ 施加曲率 $1/\epsilon_{\text{spo}}=100$ 的二次惩罚：一旦多 epoch 更新使失败轨迹比率低于 `0.99`，梯度即反向将策略**拉回坏动作**（`spo_pb` 从 `54.1%` 钉死至 `29.5%`，正负梯度余弦从 `-0.019` 翻正至 `+0.226`），同时 `6.1×` 暴涨的负优势梯度 $g_-$ 在全局梯度裁剪 `max_grad_norm = 1.0` 下严重挤占 $A>0$ 的有效步长份额——完整解释了为何 ASPO **消耗 `2.14×` 的梯度范数，参数漂移却反而减少 `30%`**。

---

### 3. 24-DoF 双臂 Inspire 灵巧手运动学解耦与双臂同步协同发现（Track 4）

<p align="center">
  <img src="results/track4_inspire_kinematics/figures/fig_inspire_kinematics_pca.svg" width="100%" alt="Track 4 24-DoF Inspire Hand Kinematics & Synergy PCA"/>
</p>

- **同状态反事实偏移分解（消除轨迹发散混杂）**：在 `FPO++` 真实访问的完全相同状态 $s_t$ 上反事实查询冻结 `Base BC`，发现 RL 对手指的修正幅度从接近期到双臂提拉期翻倍（**`+97%`**，四指屈曲 RMS `×2.04`），接触点手腕下潜深 **`6.1 cm`**（`0.885 m` vs `0.946 m`），提拉期手指闭合紧 **`+32%`**（`0.603 rad` vs `0.457 rad`）。
- **双臂反相滞后模压制（Santello 姿态协同 PCA）**：单手 6-DoF 空间在两种策略下均约 95% 一维协同；但在 **12-DoF 双臂动作 / 24-DoF 物理关节空间** 中，`Base BC` 的第二主成分 `PC2`（占 `14.3%` 动作方差）表现为右手全负、左手全正的纯 **双臂反相异步模（`R − L` lag mode）**。在线 RL（`FPO++`）将该异步模方差大幅压低 **`7.5×`（`14.3% → 1.9%`）**，将全部 24 个灵巧手关节锁定为高裕度同步抓举协同，从物理层面解释了其 `+60%`（5倍重盖）与 `+74%`（半刚度电机）零样本鲁棒性的来源。

---

### 4. 动作块级 $Q$-Critic 测试时计算扩展与流采样低温重标定（Track 3A & 3B）

<p align="center">
  <img src="results/track3b_threading_vfpo_7.2M/figures/fig_lowtemp_bon.svg" width="100%" alt="Track 3B Low-Temperature Best-of-N Scaling"/>
</p>

- **超低延迟批处理架构**：冻结 ViT 仅前向编码一次（`~2.46 ms`），在 GPU 上并行展开 $N$ 条 10 步流 ODE 积分与 `TwoStreamQCritic` 打分，`N = 1 → 32` 的单机总推理耗时仅增加 **`+1.0–2.5 ms`**（总延迟 `8.1–8.5 ms`，等效控制频率 `985–1,880 Hz`）。
- **Goodhart 悬崖诊断与低温保守集成破局**：
  - 在 `BoxCleanup` 冻结 BC 上，26 秒训练的单网络 MC $Q$ 在 `N=32` 将随机采样从 **`41.2%` 拉升至 `72.5%`**（超越确定性 `zero_sampling` 的 `67.5%`），并在 `N=64/128` 清晰复现 **Goodhart 价值过优化悬崖**（预测 $Q$ 继续上升而真实 SR 跌回 `51.2%`）；同时验证了 43 步稀疏奖励下 1-step IQL 的折扣衰减失效（`16%–26%`）与 Bootstrap 子采样导致的动作敏感度损失（`-22%`）。
  - 在亚毫米级 `Threading`（`84×84` 早期可观测性受限，`early AUROC = 0.526`）上，通过收缩初始流噪声温度 $\sigma: 1.0 \to 0.25$ 配合 **非 Bootstrap 全量数据 $K=5$ 保守集成（`LCB β=0.25, N=32`）**，零重训直达 **`74.0% ±4.4%`**（超越 `zero_sampling` 的 `70.0%`，且 `LCB` 在全部 **5/5** 组配对评测中一致击败均值打分 `Mean`）。

<details>
<summary><b>点击展开查看其余 6 张实测矢量 SVG 图表（Track 1 主学习曲线、Track 2 执行步长扫描与 30 格鲁棒性热力图、Track 3A/3B 延迟帕累托曲线）</b></summary>
<br>

- **Track 1 `TwoArmThreading` 主基准学习曲线（`0 → 7.20M`）：**
  ![](results/track1_figures/fig1_track1_learning_curves.svg)
- **Track 2 原生步长下物理 vs. 视觉鲁棒性解耦对比：**
  ![](results/track2_robustness_boxcleanup/figures/fig1_native_horizon_comparison.svg)
- **Track 2 动作块执行步长扫描（`H ∈ {4, 8, 16}`）：**
  ![](results/track2_robustness_boxcleanup/figures/fig2_horizon_sweep_grid.svg)
- **Track 2 完整 30 格零样本鲁棒性热力矩阵（`1,500` 回合）：**
  ![](results/track2_robustness_boxcleanup/figures/fig3_robustness_heatmap.svg)
- **Track 3A `TwoArmBoxCleanup` 5 曲线测试时扩展与延迟帕累托前沿：**
  ![](results/track3a_boxcleanup_bc/figures/fig_bon_scaling_curve.svg)
- **Track 3B `TwoArmThreading`（`σ = 1.0`）扩展曲线与延迟帕累托前沿：**
  ![](results/track3b_threading_vfpo_7.2M/figures/fig_bon_scaling_curve.svg)

</details>

---

## 仓库目录结构与上游解耦说明

本仓库**仅包含原创研究扩展代码、精简实验遥测汇总、11 张矢量图与双语技术文档**，完全不混入上游仓库源码。所有脚本通过环境变量 `FPO_MANIP_DIR`（默认指向 `<repo_root>/fpo-control/manipulation_experiments`）动态挂载未修改的上游 [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control)（commit `8f460e4`）：

```text
fpo-manipulation-extensions/
├── README.md                          # 英文主版 README（国际同行与学术展示）
├── README_zh.md                       # 简体中文完整版 README（国内求职面试速览）
├── LICENSE                            # MIT 开源许可与上游致谢声明
├── docs/
│   ├── FINAL_REPORT.md                # 完整技术报告（含 Propositions 1 & 2 严格推导与全量表格）
│   ├── REPO_ARCHITECTURE.md           # 上游 FPO++ 源码逐模块解析与论文-代码差异审计
│   ├── ENVIRONMENT.md                 # 依赖清单、无头 EGL 配置与单卡 RTX 4090 显存/吞吐实测
│   └── EXPERIMENTS.md                 # 冒烟测试与 Phase B / Tracks 1–4 复现命令手册
├── extensions/                        # 27 个自研 Python 与 Bash 脚本（与上游 100% 解耦）
│   ├── finetune_online_rl_diag.py     # 正负优势分离比率/梯度探针 + 无损断点续训封装
│   ├── eval_track1_200ep.py           # Track 1 统一 200 回合双模式评测器
│   ├── eval_robustness.py             # Track 2 物理/视觉扰动与执行步长矩阵评测器
│   ├── sim2real_env.py                # 进程安全 Sim2Real 包装器（电机刚度/滞后、延迟队列、本体噪声、DR）
│   ├── eval_sim2real.py               # 14 工况评测器 + 零训练动作块边界延迟对齐
│   ├── finetune_sim2real_dr.py        # Track 2B 复合域随机化 + 多视角相机 Dropout 在线 RL 微调
│   ├── q_critic_model.py              # 双流平衡 TwoStreamQCritic、集成网络与并行流 ODE 采样
│   ├── collect_q_data.py              # 紧凑 FP16 冻结视觉特征离线轨迹采集器
│   ├── train_q_critic.py              # 按回合严格划分的 MC 与 IQL 期望分位集成训练器
│   ├── eval_best_of_n.py              # Best-of-N 评测与单机 B=1 CUDA 分阶段延迟基准测试
│   ├── analyze_inspire_kinematics.py  # Inspire 灵巧手 MuJoCo 运动学审计、反事实偏移与协同 PCA
│   ├── plot_*.py                      # 6 个零第三方依赖纯 Python 矢量 SVG 绘图脚本
│   └── run_*.sh                       # 10 个支持一键冒烟与完整复现的流水线启动脚本
└── results/                           # 全量实测 CSV/JSON/MD 汇总表、aspo_diag.jsonl 与 11 张 SVG
```

---

## 快速开始与复现指南（单卡 RTX 4090 24 GB）

### 1. 零依赖一键重绘全部 11 张论文级 SVG（仅需 CPU + Python 3 标准库，`< 2 秒`）
无需安装任何深度学习或绘图库，直接基于 [`results/`](results/) 中的实测 JSON/CSV/JSONL 遥测数据重绘并校验全部图表：
```bash
git clone https://github.com/Julien5451/fpo-manipulation-extensions.git
cd fpo-manipulation-extensions

python3 extensions/plot_track1_aspo.py --results_root results --out_dir results/track1_figures
python3 extensions/plot_robustness.py --csv results/track2_robustness_boxcleanup/robustness_results.csv --out_dir results/track2_robustness_boxcleanup/figures
python3 extensions/plot_sim2real_recovery.py
python3 extensions/plot_best_of_n.py --run_dir results/track3a_boxcleanup_bc --out_dir results/track3a_boxcleanup_bc/figures
python3 extensions/plot_best_of_n.py --run_dir results/track3b_threading_vfpo_7.2M --out_dir results/track3b_threading_vfpo_7.2M/figures --title "Track 3B: Best-of-N Q-Critic on TwoArmThreading Vanilla FPO @ 7.20M (sigma=1.0)" --no_fpo_ref
python3 extensions/plot_track3b_lowtemp.py
python3 extensions/plot_inspire_kinematics.py
```

### 2. 仿真与在线 RL 环境部署（基于未修改上游 `fpo-control` @ `8f460e4`）
```bash
export FPO_ROOT="$PWD"

# 1) 克隆上游 amazon-far/fpo-control（不加 --recursive，跳过约 2 GB 的 IsaacLab 足式子模块）
git clone https://github.com/amazon-far/fpo-control.git
git -C fpo-control checkout 8f460e4415a2a6debfbeb689093f5e36140bd178

# 2) 执行官方隔离环境安装（自动配置本地 Miniconda + Python 3.10 + PyTorch 2.7.1 + MuJoCo 3.3.3）
cd fpo-control/manipulation_experiments
bash setup_env.sh
source source_env.sh

# 3) 在 fpo-control 目录外修复上游缺失的 robosuite .png 地板材质贴图（保持上游 git clean）
cd "$FPO_ROOT"
git clone https://github.com/ARISE-Initiative/robosuite.git
git -C robosuite checkout 75a4c9f4
pip install -e "$FPO_ROOT/robosuite" --no-deps

# 4) 下载官方预训练 Flow-BC 基线权重（Google Drive, ~1.5 GB）
cd "$FPO_ROOT/fpo-control/manipulation_experiments"
gdown --folder https://drive.google.com/drive/folders/1vQ3Tv-mwNZIFipp5Bv0SQlfYfIhlf8_t -O downloaded_checkpoints
cd "$FPO_ROOT"
```

### 3. 单卡 RTX 4090 数学等价配置与各 Track 一键复现
官方 L40S（48 GB）默认参数 `30 envs × 1600 steps, mb=8, ga=1` 仅 30 个三相机 MuJoCo EGL 进程即占用 `21.14 GiB` 显存，在 24 GB 显卡上必然 OOM。本仓库统一采用 **`15 envs × 3200 steps, mb=24, ga=3`**，严格保持每轮 `48,000` 环境步、`3,000` 个动作块、等效批大小 `125 × 3 = 375` 与每轮 8 次优化器更新完全不变，峰值显存仅 **`16.7 GiB`**：

```bash
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export WANDB_MODE=offline   # 如需在线同步，设置 export WANDB_ENTITY="<your-wandb-entity>"

# Track 1: TwoArmThreading 主基准 (7.20M) / ASPO 对照消融 (2.40M) + 200 回合统一评测
MODE=fpo++       SEED=0 TOTAL_TIMESTEPS=7200000 bash extensions/run_track1_threading.sh
MODE=vanilla_fpo SEED=0 TOTAL_TIMESTEPS=7200000 bash extensions/run_track1_threading.sh
MODE=aspo        SEED=0 TOTAL_TIMESTEPS=2400000 bash extensions/run_track1_threading.sh
SUITE=all NUM_EPISODES=200 bash extensions/run_track1_eval200.sh

# Track 2, 2B & Track 4: 零样本鲁棒性矩阵、14 工况 Sim2Real + 延迟对齐、灵巧手运动学 PCA 与 15-iter DR 微调
bash extensions/run_track2_robustness.sh
bash extensions/run_phaseE_run1_diag_and_kinematics.sh
bash extensions/run_phaseE_run2_sim2real_ft.sh

# Track 3A & 3B: 动作块级 Q-Critic Best-of-N 测试时扩展与低温流采样扫描
bash extensions/run_track3a_pilot.sh && bash extensions/run_track3a_v2.sh && bash extensions/run_track3a_v3_beta_check.sh
TARGET=vanilla_fpo bash extensions/run_track3b_threading.sh && bash extensions/run_track3b_lowtemp.sh
```
*（2 分钟快速冒烟验证 `SMOKE_ONLY=1` 及 Phase B 独立命令行参数详见 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)。）*

---

## 本地归档策略权重说明（`saved_policies/`）

为保证 GitHub 代码仓库轻量整洁（全仓 `< 2 MB`），训练产出的 **4 套核心 `.safetensors` 策略权重**（共约 `536 MB`，结构为 `saved_policies/<name>/policy/{config.json, model.safetensors}`）已本地完整归档并通过 `.gitignore` 排除，可按需上传至 HuggingFace Hub 或 ModelScope（魔搭社区）：

| 权重归档目录名 | 对应任务与动作步长 | 实测核心指标 | 体积 | 权重下载链接（预留） |
| :--- | :--- | :--- | :---: | :---: |
| `boxcleanup_fpo++_960k` | `TwoArmBoxCleanup` (`H=16`, 24-DoF 灵巧手) | 标称 Zero SR **98.3%–100.0%**；`100ms` 延迟对齐 **98.0%**；`0.2×` 低摩擦 **100%** | `135 MB` | `[HuggingFace (TBD)]` · `[ModelScope (TBD)]` |
| `boxcleanup_sim2real_fpo++_1.68M` | `TwoArmBoxCleanup` (`H=16`, +15-iter DR) | 标称 **98.0%**；主视角 24px 遮挡 **80.0%** (`+66%`)；本体噪声 **98.0%**；电机滞后 **90.0%** | `135 MB` | `[HuggingFace (TBD)]` · `[ModelScope (TBD)]` |
| `threading_fpo++_7.2M` | `TwoArmThreading` (`H=16`, 14-DoF 双臂穿针) | 200 回合 Zero SR **92.5% ±1.9%** / Random SR **52.5% ±3.5%** | `133 MB` | `[HuggingFace (TBD)]` · `[ModelScope (TBD)]` |
| `threading_vfpo_7.2M` | `TwoArmThreading` (`H=16`, Vanilla FPO) | 200 回合 Zero SR **68.0% ±3.3%**；配合 Track 3B-v2 BoN (`σ=0.25, N=32`) 达 **74.0%** | `133 MB` | `[HuggingFace (TBD)]` · `[ModelScope (TBD)]` |

---

## 致谢与引用（Acknowledgments & Citation）

本项目构建于 Amazon FAR、UC Berkeley、Stanford、HKU 与 CMU 联合开源的官方 [**FPO++ (`amazon-far/fpo-control`)**](https://github.com/amazon-far/fpo-control) 代码库之上，并受益于 [Robosuite](https://github.com/ARISE-Initiative/robosuite)、[DexMimicGen](https://github.com/NVlabs/dexmimicgen)、[LeRobot](https://github.com/huggingface/lerobot) 与 [DPPO](https://github.com/irom-lab/dppo) 等优秀开源工作，谨向原作者团队致以诚挚感谢。

```bibtex
@article{yi2026fpo,
  title   = {Flow Policy Gradients for Robot Control},
  author  = {Yi, Brent and Choi, Hongsuk and Singh, Himanshu Gaurav and Huang, Xiaoyu and Truong, Takara E. and Sferrazza, Carmelo and Ma, Yi and Duan, Rocky and Abbeel, Pieter and Shi, Guanya and Liu, Karen and Kanazawa, Angjoo},
  journal = {arXiv preprint arXiv:2602.02481},
  year    = {2026}
}
```
