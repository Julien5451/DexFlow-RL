<div align="center">

# DexFlow-RL | FPO++ 灵巧操作单卡复现、优化理论、Sim2Real、视触觉 RL 与 Shadow Hand 扩展研究

**[English](README.md)** | **简体中文**

[![Flow Matching](https://img.shields.io/badge/策略-Flow_Matching_ODE-0284C7)](#)
[![Online RL](https://img.shields.io/badge/微调-在线强化学习_(FPO++)-059669)](#)
[![Dexterous Hands](https://img.shields.io/badge/控制-24自由度双灵巧手_%2B_20自由度_Shadow_Hand-7C3AED)](#)
[![Visuo-Tactile](https://img.shields.io/badge/触觉-非对称Critic_%2B_跨模态蒸馏-EA580C)](#)
[![Sim2Real](https://img.shields.io/badge/Sim2Real-延迟对齐_%2B_多视角DR-D97706)](#)
[![Hardware](https://img.shields.io/badge/算力-单卡_RTX_4090_(24GB)-334155)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**50秒演示视频**](assets/demo_dexflow_rl.mp4) · [**成功与失败对比**](docs/CASE_STUDIES.md) · [**上游与个人贡献边界**](docs/UPSTREAM_VS_CONTRIBUTIONS.md) · [**汇总数据**](results/SUMMARY_MASTER.md) · [**完整技术报告**](docs/FINAL_REPORT.md) · [**P0 补充消融实测**](docs/P0_FOLLOWUP_EXPERIMENTS.md)

</div>

---

> **一句话定位：** 基于 [**FPO++** (*Flow Policy Gradients for Robot Control*, arXiv:2602.02481)](https://arxiv.org/abs/2602.02481) 的单卡（`1× RTX 4090`）**八大主线（Track 1–8）全链路科研与工程扩展**，完整覆盖 **24-DoF 双臂 Inspire 灵巧手**、**14-DoF 亚毫米穿针**、**20-DoF Shadow Hand 手内转魔方**、**Flow-RL 信任域优化理论**、**Sim2Real 延迟与遮挡恢复**、**视触觉 RL 与跨模态蒸馏**、以及 **测试时 Best-of-$N$ $Q$-Critic 扩展**；全过程保持上游 [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control)（`8f460e4`）**100% 零修改**。

---

## 项目演示视频（50秒）与成败案例预览

<p align="center">
  <img src="assets/demo_preview.gif" width="88%" alt="DexFlow-RL 50秒项目演示预览"/>
</p>

<p align="center">
  <b>▶ 观看完整视频与新增实测切片：</b>
  <a href="assets/demo_dexflow_rl.mp4"><b>50秒项目演示视频（4.2 MB）</b></a> &nbsp;|&nbsp;
  <a href="assets/success_vs_failure_comparison.mp4"><b>39秒成功 vs. 失败同屏对比（3.7 MB）</b></a> &nbsp;|&nbsp;
  <a href="docs/CASE_STUDIES.md"><b>完整失败归因与恢复路径分析</b></a><br>
  <b>7 段补录压力测试实拍视频（<code>assets/clips/</code>）：</b>
  <a href="assets/clips/track2b_dr_occ24_pass.mp4">Track 2B 24px 遮挡恢复</a> ·
  <a href="assets/clips/track2b_lat100_raw.mp4">100ms 未对齐(失败)</a> vs. <a href="assets/clips/track2b_lat100_aligned.mp4">100ms 相位对齐(成功)</a> ·
  Track 7 遮挡+滑移：<a href="assets/clips/track7_armA_occ_slip.mp4">Arm A</a> / <a href="assets/clips/track7_armB_occ_slip.mp4">Arm B</a> / <a href="assets/clips/track7_armC_occ_slip.mp4">Arm C</a> / <a href="assets/clips/track7_armD1_occ_slip.mp4">Arm D1</a>
</p>

---

## 从上游 FPO++ 到个人贡献的清晰边界

本仓库**严格不修改、不内嵌**上游 [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control)（`8f460e4`）。所有原创扩展、诊断工具、环境封装、网络模块、评测脚本和图表全部独立存放于 [`extensions/`](extensions/)、[`configs/`](configs/)、[`docs/`](docs/) 与 [`results/`](results/)。完整逐文件对照见 [**`docs/UPSTREAM_VS_CONTRIBUTIONS.md`**](docs/UPSTREAM_VS_CONTRIBUTIONS.md)。

| 模块层级 | 上游 `amazon-far/fpo-control` 提供内容 | `DexFlow-RL` 个人原创工作 |
| :--- | :--- | :--- |
| **基础策略与权重** | `FlowMatchingPolicy`、`ViT`、`isaaclab_fpo`、预训练 Flow-BC 权重 | **零修改复用**，严格锁死 commit 并系统审计论文公式与源码细节差异（[`REPO_ARCHITECTURE.md`](docs/REPO_ARCHITECTURE.md)）。 |
| **单卡工程与 7 模块审计** | 官方 `30×1600, mb=8` 面向 48 GB L40S（24 GB 卡仅 EGL 即占 `21.14 GiB` OOM） | 数学等价单卡方案 **`15×3200, mb24/ga3`**（`16.7 GiB`）、无侵入纹理修复、以及覆盖 7 个模块的深度审计修复与 4 项重跑（`*_audit_clean/`）。 |
| **优化理论（Track 1 & 6）** | `ppo` / `aspo` 信任域开关 | 构建正负优势拆分梯度与比率探针（`aspo_diag.jsonl`），提出并验证 **命题 1–2** 与 **ASPO 梯度悖论**，在 Isaac Lab `Go2` 上跨仿真器复现验证（`ε=0.01` 下 `PPO 2.71× ASPO`）。 |
| **Sim2Real、运动学与测试时扩展（Track 2–4）** | 仅含无扰动名义仿真评测 | 独立实现 `sim2real_env.py`、零训练动作块延迟对齐（`58%→98%`）、15 iter 多视角 DR（`14%→80%`）、`TwoStreamQCritic` Best-of-$N$（`+1.0 ms`）、以及 24-DoF Santello 协同 PCA（`7.5×↓` 双手反相失步）。 |
| **生成式 IL、可塑性与蒸馏飞轮（Track 5）** | 仅含标准 `u/u` BC 预训练脚本 | `33×` 内存缓存 IL 消融（`x0/x0` `96%/96%`、揭露 UNet FiLM `71–83%` 参数膨胀）、证伪「收敛 BC 丧失 RL 可塑性」（`+56.6%`）、构建 RL→BC 蒸馏飞轮（`H=8` 达 **`89%` Zero**，`9.3×↓` 抖动）。 |
| **视触觉 RL、跨模态蒸馏与 P0 严谨验证（Track 7 + P0）** | 上游完全不包含 | MuJoCo 26-geom 接触力学审计、**零初始化残差触觉适配器**（Iter 0 `max \|Δa\|=0.0`）、`TwoStreamTactileCritic`、3,600-ep 审计洁净评测矩阵，以及 **P0 实验 1–3 共 `25,300` 局全量实测**（延迟解耦、3 种子硬件可部署触觉阶梯、3 种子同宽 Critic 独立消融）。 |
| **20-DoF Shadow Hand BC→RL（Track 8）** | 上游 Isaac Lab 仅含足式运动 | 将 `isaaclab_fpo` 迁移至 **20-DoF Shadow Hand 手内转魔方**，定位共享梯度裁剪 Critic 饿死问题（`value_loss_coef=1e-3`），搭建双专家多模态 BC→RL 与 `~280k` 局 7 工况 OOD 基准（**7/7 全胜**，为 `Gauss BC→PPO` 的 **`2.72×`**）。 |

---

## 全项目核心实验总览（Track 1–8，审计洁净版数据）

完整结构化配置与汇总账本：[`configs/training_configs_master.json`](configs/training_configs_master.json) · [`results/SUMMARY_MASTER.md`](results/SUMMARY_MASTER.md) · [`SUMMARY_MASTER.csv`](results/SUMMARY_MASTER.csv) · [`SUMMARY_MASTER.json`](results/SUMMARY_MASTER.json)。

| 主线 | 任务与本体 | 审计验证核心指标 | 核心科学发现与工程贡献 |
| :--- | :--- | :--- | :--- |
| **Phase B**<br>单卡复现 | `TwoArmBoxCleanup`<br>*(24-DoF 双 Inspire 灵巧手)* | **98.3%–100.0%** Zero SR、**88.3%** Rand SR（`480k–960k`） | `15×3200, mb24/ga3` 压至 **16.7 GiB 显存**且保持完全一致的 `375` 等效批大小，精准复现论文 Fig. 5。 |
| **Track 1**<br>优化理论 | `TwoArmThreading`<br>*(14-DoF 精密穿针，**2,800** 局)* | **`FPO++` 92.5% / 52.5%** vs. `Vanilla FPO` **68.0% / 34.0%**（$+24.5\%, z=6.4\sigma$）；`ASPO @ 2.4M` **45.0% / 16.0%** | 揭示 **两幕式速度-稳定性权衡** 与 **ASPO 梯度悖论**（梯度大 `2.14×` 但漂移小 `30%`），给出严格 **命题 1–2**。 |
| **Track 2 & 2B**<br>Sim2Real 恢复 | `TwoArmBoxCleanup`<br>*(14 项 Sim2Real 诊断，**2,900+** 局)* | `100 ms` 延迟对齐（0 训练）：`58% →` **`98.0%`**；15 iter DR：`24px` 遮挡 `14% →` **`80.0%`**（名义 **`98%`**） | 发现 **物理与视觉鲁棒性分离**、**零训练动作块相位对齐** *(已由 P0 实验 2 解耦验证)* 与 **冻结 ViT 多视角融合恢复**。 |
| **Track 3A & 3B**<br>测试时 Best-of-$N$ | `BoxCleanup` BC & `Threading` VFPO | `BoxCleanup`: `41.2% →` **`72.5%`**（`N=32, +1.0ms`）；洁净 CDQ2 IQL `26.2%→` **`46.2%`**；`Threading`: `37% →` **`74.0%`**（`σ=0.25, LCB`） | `TwoStreamQCritic`（`985–1,880 Hz`）；定位 **Goodhart 悬崖**（`N=64`）、稀疏 TD 衰减与 **低温采样救援**。 |
| **Track 4**<br>灵巧手运动学 | `TwoArmBoxCleanup`<br>*(24-DoF，零训练)* | 双手反相失步 **`PC2` 压降 `7.5×`**（`14.3% → 1.9%`）；抬升指尖漂移 **`+97%`**；手腕下沉 `-6.1 cm` | 反事实同态偏移 + Santello 协同 PCA，从运动学解释零 DR 负载/刚度鲁棒性来源。 |
| **Track 5A/5B/5C**<br>IL、可塑性与蒸馏 | `Can` & `TwoArmThreading`<br>*(审计洁净重跑)* | `5A`：**`x0/x0` 96%/96%**；`5B`：收敛 BC 微调完胜欠拟合 BC（**`+56.6%`**）；`5C` *(洁净版)*：**`89.0% / 58.0% @ H=8`**（`9.3×↓` 抖动，`56s`） | 揭露 UNet FiLM 参数膨胀、证伪可塑性丧失假说、彻底打破 `H=8` 视野锁死（`11% → 89%`）。 |
| **Track 6**<br>跨仿真器验证 | Isaac Lab `Go2` & `G1`<br>*(4,096 并行，洁净版)* | 紧裁剪 `ε=0.01`：**`PPO +23.18`** vs. **`ASPO +8.54`**（**`2.71×`**！）；`ε=0.05` `PPO 39.31 > ASPO 38.95`；`G1 25.47` | 在 GPU 并行足式机器人上跨范式实证 **命题 2**（更新后比率探针 + EMA 评估）。 |
| **Track 7**<br>视触觉 RL 与蒸馏 | `TwoArmBoxCleanup`<br>*(审计洁净版，**3,600** 局)* | 接触审计：接近力 `34×↓`、抬升法向力 `1.95×`；**`Arm B` #1 RL（`67.1%` 7扰动、`84%` 遮挡+滑移、`74%` 名义）**；**`Arm C`（`65.7%`, 无偏断触觉 `+2.9%`）**；**`D1/D2`** 保留 `92–96%`，**抖动降 `4.2–6.8×`** | 零初始化残差触觉适配器（Iter 0 严格等价）、无偏因果断触觉转正（重滑移 `+18%`）、以及高平滑跨模态蒸馏（`D2` 噪声+滑移 **`84%` #1**）。*(由下方 P0 实验 1 & 3 深入验证)* |
| **Track 8**<br>Shadow Hand | `Isaac-Repose-Cube-Shadow`<br>*(20-DoF，**~280k** 局 OOD)* | **从零训练（`163.8M`）：** `PPO 25.71–26.00`（`12.61` OOD）> `FPO-PPO 16.25`。**生成式 BC→RL（`65.5M`，核心研究问题）：** **`Flow BC→FPO-ASPO ε=0.01`** 横扫 **7/7**（**`16.18` 名义 / `7.53` 6-OOD**，**`2.72×`** `Gauss BC→PPO` `2.77`） | **核心问题界定：** *给定已具备多模态操作能力的生成式预训练策略，如何通过在线 RL 同时提升名义与 OOD 表现而不破坏原有技能？* 验证 **ASPO 双刃剑效应**。 |
| **P0 实验 2**<br>延迟相位解耦 | `TwoArmBoxCleanup`<br>*(60 格 × 100 = **6,000** 局)* | `0ms` `[2:16]-[0:14]` 为 `-6%/-9%`；5 个延迟工况纯提频 `[0:14]-[0:16]` **9/10 反跌**（`-2.6%/-9.6%`），同周期相位对齐 `[2:16]-[0:14]` **10/10 暴涨 `+12%~+46%`**（均值 **`+27.4%/+29.0%`**，`100ms` **`95%/97%`**，抖动+丢帧 **`86%/89%`**） | 严格双分离实证（`Peak VRAM 23,881 MiB`）：零训练延迟补偿增益完全源于相位对齐，而非缩短重规划周期。 |
| **P0 实验 3**<br>可部署触觉阶梯 | `TwoArmBoxCleanup`<br>*(6 级 × 3 种子 = **8,100** 局)* | 零特权 Core Stress 单调爬升并反超 Oracle：`T0 65.1% → T1 68.9% / T2 68.4% →` **`T3 70.4%`**（`occ+slip` 全场 `#1` **`82.7%`**）→ **`T4 71.3%`**（Core `#1`）> `T5 Oracle 69.8%`；`T4` 在 `30N` 饱和+零漂下掉至 `64.0%` | 彻底剥离真 `μ`/物体 ID/精确 3D 坐标（`Peak VRAM 15,265 MiB`）；**`T3_normal_shear`** 综合最优（Core `70.4%` / Sensor `76.3%`：`80.7%` 饱和零漂、`80.0%` 坏死）。 |
| **P0 实验 1 (完整 3-Seed)**<br>触觉 vs 力矩消融 | `TwoArmBoxCleanup`<br>*(14 臂 224 格 = **11,200** 局)* | `best_balanced` (`n=3`)：`B0 52.9%` → `BQ 59.1% (+6.3%)` → `BT 60.7% (+7.8%)` << **`BTQ 74.6% (+21.7%)`** All-7、**`65.3% (+38.8%)`** 4-Occ（`latest`：**`75.0%`** / **`61.7%`**，名义 **`97.3%`**）；`BTQ_clean30` 名义 **`100.0%`** | 同宽 `TwoStreamTactileCritic`（`Peak 17,650 MiB`）：**3-seed 证实严格单调 + 超加性互补（`B0 < BQ < BT << BTQ`）**，超出单模态之和 **`+7.6%~+9.1%`**（All-7）与 **`+20.8%~+22.5%`**（4-Occ）！ |

---

## 核心实验可视化

### 1. Track 7（审计洁净版）：视触觉 Flow RL 与跨模态蒸馏（`3,600` 局）

<p align="center">
  <img src="results/track7_visuotactile_audit_clean/figures/fig2_track7_audit_clean_5arm.svg" width="100%" alt="Track 7 审计洁净版 5 组对比"/>
</p>

### 2. Track 8：20-DoF Shadow Hand 多模态生成式 BC→RL 与 7 工况 OOD 鲁棒性

<p align="center">
  <img src="results/track8_shadow_hand/figures/fig2_track8_partB_bc_to_rl.svg" width="100%" alt="Track 8 Part B 多模态 BC 到 RL"/>
</p>
<p align="center">
  <img src="results/track8_shadow_hand/figures/fig3_track8_partC_robustness.svg" width="100%" alt="Track 8 Part C 7 工况 OOD 鲁棒性"/>
</p>

> **明确区分「从零 RL」与「生成式预训练策略在线微调」：** 在纯仿真从零训练设定下（Part A，`163.8M` 步），原生 RSL-RL 高斯 PPO 仍是最高上限（`25.71–26.00` / `12.61` 6-OOD）。而 Part B & C（`65.5M` 步）聚焦真实具身基础模型后训练的核心难题——**给定已具备多模态技能的生成式预训练策略（双专家 `200k` 数据，`L2 = 3.707`），如何在不发生灾难性遗忘的前提下用在线 RL 持续提分**。在此设定下，`Gaussian BC → PPO` 剧烈塌陷（`14.45 → 2.62 → 7.64`，OOD 仅 `2.77`），而 **`Flow BC → FPO-ASPO (ε=0.01)`** 零塌陷并横扫全部 **7/7** 工况（**`16.18` 名义 / `7.53` 6-OOD**，唯一同时超越 BC 名义与全部 6 项 OOD 的 RL 策略）。

### 3. 成功与失败案例对比图谱

<p align="center">
  <img src="assets/fig_success_vs_failure_grid.png" width="100%" alt="成功与失败案例可视化关键帧对比"/>
</p>

*(完整 8 类失败模式归因与恢复表见 [`docs/CASE_STUDIES.md`](docs/CASE_STUDIES.md)，同屏视频见 [`assets/success_vs_failure_comparison.mp4`](assets/success_vs_failure_comparison.mp4)。)*

---

## P0 深度消融与实机可迁移性实测结果（`25,300` 局评测，全部完成）

针对代码审查提出的三项核心科学追问，本仓库已全部完成 **P0 实验 2（完整版）**、**P0 实验 3（完整 3-seed 版）** 与 **P0 实验 1（核心 4 组完整 3-seed + 2 对照组，14 臂 / 224 格 / `11,200` 局）** 的 RTX 4090 实测（详见 [**`docs/P0_FOLLOWUP_EXPERIMENTS.md`**](docs/P0_FOLLOWUP_EXPERIMENTS.md)）：

<p align="center">
  <img src="results/p0_exp2_latency_decoupling/fig_p0_exp2_latency_decoupling.svg" width="100%" alt="P0 实验 2 延迟相位对齐 vs 重规划频率解耦"/>
</p>
<p align="center">
  <img src="results/p0_exp3_deployable_tactile/eval/fig_p0_exp3_deployable_tactile.svg" width="100%" alt="P0 实验 3 零仿真特权 6 级硬件可部署触觉阶梯"/>
</p>
<p align="center">
  <img src="results/p0_exp1_tactile_ablation/eval_merged/fig_p0_exp1_tactile_ablation.svg" width="100%" alt="P0 实验 1 完整 3-Seed 同宽 Critic 触觉与力矩独立消融"/>
</p>

1. **P0 实验 2 — 延迟相位对齐 vs. 重规划频率解耦（60 格 × 100 局 = `6,000` 局，`Peak VRAM 23,881 MiB`，已完成）：** `0 ms` 反事实自洽（`[2:16]-[0:14]` 下降 `-6.0% / -9.0%`）；在全部 5 个延迟工况（`50ms / 100ms / random / jitter / 100ms+jitter+15%丢帧`，10/10 组）中，纯提频 `[0:14]-[0:16]` **9/10 反跌**（均值 `-2.6% / -9.6%`），而同周期相位对齐 `[2:16]-[0:14]` **10/10 暴涨 `+12% ~ +46%`**（均值 **`+27.4% / +29.0%`**；`100 ms` 达 **`95% / 97%`**；最恶劣 `100ms+jitter+framedrop` 达 **`86% (+42%) / 89% (+46%)`**）。
2. **P0 实验 3 — 零仿真特权 6 级硬件可部署触觉阶梯（6 级 × 3 seeds × 9 工况 = `8,100` 局，`Peak VRAM 15,265 MiB`，3-Seed 已完成）：** 彻底剥离仿真真 `μ`、物体 `geom_id` 与精确 3D 坐标后，Core Stress 单调爬升并反超 Sim Oracle：`T0 (65.1%) → T1_torque (68.9%) / T2_normal (68.4%) → T3_normal_shear (70.4%, compound_occlude_slip 全场 #1 82.7%) → T4_array_2x2 (71.3% Core #1)` > `T5_oracle (69.8%)`。在真实传感器退化边界下，`T4` 在 `30N` 饱和+零漂时掉至 `64.0%`（Sensor `73.9%`），**`T3_normal_shear`** 综合最优（Core `70.4%` / Sensor `76.3%`：饱和零漂 `80.7%`、25% 坏死 `80.0%`）。
3. **P0 实验 1 — 同宽 `TwoStreamTactileCritic` 触觉 vs. 力矩独立消融（完整 3-Seed 核心 4 组 + 2 对照，14 臂 × 224 格 = `11,200` 局，`Peak VRAM 17,650 MiB`，已完成）：** 3-seed 结果证实**严格单调 + 超加性互补（`B0 < BQ < BT << BTQ`）**：`best_balanced` (`n=3`) 上 All-7 从 `B0 (52.9% ±10.0%) → BQ (59.1% ±18.9%, +6.3%) → BT (60.7% ±11.3%, +7.8%) <<` **`BTQ (74.6% ±16.6%, +21.7%)`**，4-Occ/Comp 从 `26.5% ±8.7% → 35.2% ±31.3% → 35.8% ±18.1% <<` **`65.3% ±18.3% (+38.8%)`**（`latest`：`BTQ` **`75.0% ±16.6%` [+20.6%]** All-7 / **`61.7% ±24.3%` [+31.0%]** 4-Occ，名义 **`97.3% ±2.3%`**；单力矩在遮挡下方差极大 `SD ±31–33%`）。`BTQ` 在 All-7 上超过单模态增益之和 **`+7.6% ~ +9.1%`**，在 4-Occ/Comp 上超过单模态之和 **`+20.8% ~ +22.5%`**！同时 `B_shuffle (n=1)` 在 `occ_agentview` 仅 `10% / 14%`（远低于 `BTQ` 的 `52.7% / 51.3%`），`BTQ_clean30` 双选模名义 **`100.0%`**（All-7 `72.9% / 72.0%`，4-Occ `60.5% / 58.5%`）。

---

## 致谢与引用

本项目基于 Amazon FAR、UC Berkeley、Stanford、HKU 与 CMU 开源的 [**FPO++ (`amazon-far/fpo-control`)**](https://github.com/amazon-far/fpo-control) 构建，并依托 Robosuite、DexMimicGen、LeRobot、NVIDIA Isaac Lab 与 RSL-RL。完整英文文档、目录树与一键复现命令参见 [`README.md`](README.md) 及 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)。
