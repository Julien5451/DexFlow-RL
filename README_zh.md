<div align="center">

# DexFlow-RL：具身操作与多指灵巧手 Flow Matching 在线强化学习后训练研究

**[English](README.md)** | **简体中文**

[![Project Page](https://img.shields.io/badge/项目主页-GitHub_Pages-D9381E)](https://julien5451.github.io/DexFlow-RL/?lang=zh)
[![Flow Matching](https://img.shields.io/badge/策略-Flow_Matching_ODE-18181B)](#)
[![Online RL](https://img.shields.io/badge/后训练-在线强化学习与策略蒸馏-3F3F46)](#)
[![Dexterous Hands](https://img.shields.io/badge/控制-24自由度因时灵巧手_%2B_Shadow_Hand-52525B)](#)
[![Simulators](https://img.shields.io/badge/平台-MuJoCo_%2B_IsaacLab_(4096并行)-71717A)](#)
[![Hardware](https://img.shields.io/badge/算力-单卡_RTX_4090_(24GB)-71717A)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-18181B.svg)](LICENSE)

[**项目学术主页**](https://julien5451.github.io/DexFlow-RL/?lang=zh) · [**50秒演示视频**](assets/demo_dexflow_rl.mp4) · [**失败与恢复案例分析**](docs/CASE_STUDIES.md) · [**实验数据总表**](results/SUMMARY_MASTER.md) · [**完整技术报告**](docs/FINAL_REPORT.md) · [**复现命令指南**](docs/EXPERIMENTS.md)

</div>

---

面向双臂精密操作、多指灵巧手抓取/掌内旋转及足式控制场景，针对模仿学习泛化受限、生成式策略在线微调易失稳及真机部署鲁棒性不足等问题，本项目基于开源 [`amazon-far/fpo-control`](https://github.com/amazon-far/fpo-control) 代码库，在 **MuJoCo/Robosuite** 与 **NVIDIA IsaacLab** 平台上使用单张 **RTX 4090 (24 GB)** 构建了从 **Flow Matching 预训练、在线 RL 微调、视触觉融合、跨模态蒸馏到抗扰动部署**的完整研究闭环。

<p align="center">
  <img src="assets/demo_preview.gif" width="88%" alt="DexFlow-RL 50秒项目演示预览"/>
</p>

<p align="center">
  <b>▶ 实拍演示视频：</b>
  <a href="assets/demo_dexflow_rl.mp4"><b>50秒项目总览视频（4.2 MB）</b></a> &nbsp;·&nbsp;
  <a href="assets/success_vs_failure_comparison.mp4"><b>39秒失败 vs. 恢复同屏对比（3.7 MB）</b></a><br>
  <b>压力测试单场景切片：</b>
  <a href="assets/clips/track2b_dr_occ24_pass.mp4">主视角遮挡恢复</a> ·
  <a href="assets/clips/track2b_lat100_raw.mp4">100ms 延迟未补偿(失败)</a> vs. <a href="assets/clips/track2b_lat100_aligned.mp4">100ms 跳步补偿(成功)</a> ·
  遮挡+打滑对比：<a href="assets/clips/track7_armA_occ_slip.mp4">纯视觉 RL</a> / <a href="assets/clips/track7_armB_occ_slip.mp4">非对称触觉 Critic</a> / <a href="assets/clips/track7_armC_occ_slip.mp4">视触觉融合</a> / <a href="assets/clips/track7_armD1_occ_slip.mp4">跨模态蒸馏学生</a>
</p>

---

## 核心实验结论总览

| 研究主线 | 实验平台与任务 | 核心定量指标 | 关键科学结论与工程发现 |
| :--- | :--- | :--- | :--- |
| **1. 单卡复现与信任域梯度诊断** | MuJoCo `TwoArmBoxCleanup`、`TwoArmThreading`；IsaacLab `Go2`、`G1`、`Shadow Hand`（`4,096` 并行） | `BoxCleanup`：**`76.5% → 99.5%`**（显存压至 `16.7 GB`）；`Threading`：**`16.0% → 92.5%`**（优于 `Vanilla FPO 68.0%`、`ASPO 45.0%`）；`Shadow Hand` 多模态 BC→RL：**`16.18` 标准 / `7.53` 扰动均值**（为 `Gauss BC+PPO` 的 **`2.72 倍`**） | 修正 Huber 损失与逐样本裁剪将似然比稳在 `[0.88, 1.30]`、梯度范数降 `4.4` 倍；`ASPO` 负向惩罚梯度达正向 `3.06` 倍，在从零或弱 BC 下拖累更新（`Go2 ε=0.01` 时 `PPO` 为 `ASPO` `2.71` 倍），但在强 BC 基座下充当隐式约束防遗忘。 |
| **2. Sim2Real 鲁棒性、延迟跳步补偿与抓握行为分析** | `TwoArmBoxCleanup`（双臂 24 自由度因时灵巧手，14 项仿真扰动） | **14 项扰动均值：** `42.1% →` **`78.6%`**（主视角遮挡 `14% →` **`80.0%`**）；**`100 ms` 零训练跳步：** `~60% →` **`95%–98%`**（时延抖动+15%丢帧达 **`86%–89%`**，较同频对照高 **`+27.4%–29.0%`**）；**同步合抱 `PC1`：** `84.1% →` **`95.6%`** | 零训练动作序列跳步的收益严格源于相位对齐而非重规划提频；轨迹与 PCA 证实 RL 微调使手腕深探 `2.4 cm`、四指闭合 `+26.4%`、双手间距 `+3.2 cm`，并将左右手不同步分量从 `14.3%` 压低至 `1.9%`（降 `7.5` 倍）。 |
| **3. 视触觉强化学习、跨模态蒸馏与去特权传感验证** | `TwoArmBoxCleanup`（108 维接触力 + 48 维力矩；6 档真机传感器规格） | **仅 Critic 见触觉：** 7 项扰动均分最高 **`67.1%`**（vs. 纯视觉 `61.1%`；策略与 Critic 均见触觉在 5 倍重载达 **`88%`**）；**跨模态蒸馏学生：** 保留 **`92%–96%`** 性能且抖动降 **`4.2–6.8 倍`**；**同宽 Critic 消融：** `52.9% < 59.1% < 60.7% <<` **`74.6%`**；**72 维法/切向力：** **`70.4% > 69.8%`** | `mj_contactForce` 揭示抬升期合力增至 `1.95` 倍且 `55%–56%` 帧临近打滑；触觉与关节力矩在 Critic 中呈显著超加性互补；彻底剥离摩擦系数、物体 ID 与精确 3D 坐标后，72 维法/切向力优于含仿真特权信息策略并耐受 `30N` 饱和零漂（`80.7%`）。 |
| **4. 流策略预训练消融与 BC 收敛度可塑性分析** | `PickPlaceCan`（单臂抓取放置，`1k` vs. `6k` 步 BC 微调对比） | **预测终点 $x_0$：** 零噪声/随机成功率 **`96% / 96%`**（vs. 速度场 $u$ `92% / 46%`）；**1D-UNet：** **`82.6%`** 参数耗于 FiLM 层冗余；**`6k` vs. `1k` 基座微调：** 零噪声达 **`100.0%`**（`1k` 基座 `86.7%–91.7%`），随机采样 **`88.3%` vs. `31.7%`** | 预测终点动作 $x_0$ 消除了随机与零噪声采样鸿沟；定位 1D-UNet 推理慢、收敛慢的根因在于 FiLM 条件调制层参数膨胀；证实充分收敛的 BC 虽分布收窄近 3 倍，但在线 RL 微调上限反而更高。 |
| **5. 推理时重排序评估与 RL-to-BC 策略蒸馏** | `TwoArmBoxCleanup` 与 `TwoArmThreading`（300 条成功轨迹蒸馏） | **Best-of-$N$ 重排序：** 扣木盒 BC `41.2% →` **`72.5%`**（`N=32`，`N=64` 因估值漏洞反跌至 `51.2%`）；穿针调小噪声 $\sigma_0=0.25$ 单次即达 **`71%`**；**RL-to-BC 蒸馏：** 高频 `H=8` 由 `11%` 提至 **`89.0%`**，**动作抖动降 `9.3 倍`**，2 步 ODE 达 **`76.7% > 71.7%`** | 离线打分多采样在大 $N$ 下触发估值过拟合、在精密穿针早期区分度近盲猜（`AUC 0.53`），明确了转向**策略蒸馏**的路线——一举解决高频短步长（`H=8`）闭环失稳与真机高急动度抽搐问题。 |

---

## 1. 流匹配在线 RL 单卡复现与信任域梯度诊断（MuJoCo & IsaacLab）

### 1.1 单卡 24 GB 等价复现与裁剪目标稳定性分析（`TwoArmBoxCleanup` & `TwoArmThreading`）
- **单卡 24 GB 显存压缩与等价训练：** 原文默认使用 48 GB L40S（`30 env × 1600 steps, grad_accum=1`），30 个并行相机渲染进程仅 EGL 即占 `21.1 GB`。通过重配为 **`15 env × 3200 steps, num_minibatches=24, grad_accum=3`**，在保持每轮 `48,000` 交互步与 `375` 等效批大小完全不变的前提下将峰值显存压至 **`16.7 GB`**，在双臂 24 自由度因时（Inspire）灵巧手 `TwoArmBoxCleanup` 任务上将成功率由基座 BC 的 **`76.5%` (`153/200`) 提升至 `99.5%` (`199/200`)**。
- **正负优势梯度与代理比率诊断（`TwoArmThreading`，每模型 `200` 局评测）：** 从基座 BC（`16.0%`, `32/200`）微调至 `7.2M` 步，**`FPO++` 达 `92.5%`**，显著优于 **`Vanilla FPO`（`68.0%`）** 与 **`ASPO`（`45.0%`）**：
  - **`FPO++` vs. `Vanilla FPO`：** `Vanilla FPO` 对整段动作求 MSE 均值后再取指数，易产生极端似然比尖峰（最高达 `10.46`，裁剪饱和率 `90.6%`），训练中途剧烈震荡崩跌；`FPO++` 依靠修正 Huber 损失与逐样本紧裁剪将似然比稳定在 **`[0.88, 1.30]`**，更新前梯度范数降低 **`4.4–5.5` 倍**（`0.31` vs. `1.70`）。
  - **`ASPO` 失效根因：** 分别统计“好动作”（$A_t > 0$）与“坏动作”（$A_t \le 0$）产生的梯度后发现，在小裁剪阈值（$\epsilon = 0.01$）下，`ASPO` 二次惩罚项对负优势样本产生的回拉梯度中位数达正向梯度的 **`3.06` 倍**（均值 `3.89` 倍），严重挤占正向更新份额并将参数探索距离压缩 `30%`，导致策略原地踏步（锁定该停滞机理后在 `2.4M` 步主动提前终止以节省单卡算力）。

<p align="center">
  <img src="assets/figures/fig01_threading_rl_and_trust_region.svg" width="100%" alt="双臂穿针在线 RL 训练曲线与信任域梯度诊断"/>
</p>
<p align="center"><sub><b>图 1：</b>(a) 双臂穿针任务三种流匹配 RL 目标成功率曲线（FPO++ 达 92.5%）；(b) 更新前策略梯度范数对比（FPO++ 较 Vanilla FPO 降 4.4–5.5 倍）；(c) 负/正优势梯度比与参数漂移（ASPO 负向梯度达正向约 3 倍，限制策略探索）。</sub></p>

### 1.2 IsaacLab `4,096` 并行环境迁移与 24 自由度 Shadow Hand 掌内转魔方
- **腿足机器人跨平台验证（`Unitree-Go2` & `Unitree-G1`）：** 在 `4,096` 并行 GPU 环境中复现 Go2 与 G1（`25.47`）控制，并在 Go2 上验证小裁剪阈值 $\epsilon = 0.01$ 下 `ASPO` 的过度保守性（回报由 `36.10` 跌至 `8.54`，同配置 **`FPO++` 达 `23.18`，为 `ASPO` 的 `2.71` 倍**）。
- **24 自由度（20 主动自由度）`Shadow Hand` 掌内转魔方全流程实验：**
  - **解决共享梯度裁剪压制策略更新：** 针对成功奖励峰值导致价值损失过大、在全局共享梯度裁剪下挤占策略梯度的问题，引入 `value_loss_coef = 1e-3` 恢复策略有效更新；从零训练 `1.64` 亿步下高斯 PPO 最强（`26.0` 次连续成功）。
  - **多模态 BC 预训练接 RL 微调与 `ASPO` 双刃剑效应：** 从两个指法差异显著的专家各采 `10` 万条轨迹混合训练高斯 BC（`14.45` 次）与 Flow BC（`14.03–14.52` 次），再微调并置于**标准环境 + 6 项物理扰动**（`2×` 重块、`0.5×` 轻块、`0.4×` 低摩擦、`2×` 高阻尼、1 步动作延迟、复合扰动，共约 `28` 万局评测）测试。**`Gaussian BC → PPO` 发生严重遗忘掉点（标准 `14.45 → 7.64`，扰动均值仅 `2.77`）**，而 **`Flow BC → FPO-ASPO (ε=0.01)` 在全部 7 项场景均居第一（标准 `16.18` 次，扰动均值 `7.53` 次，达前者的 `2.72` 倍）**——揭示 `ASPO` 的强回拉在弱基座下阻碍探索，但在强多模态 BC 基座下恰能充当隐式正则约束防止遗忘。

<p align="center">
  <img src="assets/figures/fig02_isaaclab_locomotion_and_shadow_hand.svg" width="100%" alt="IsaacLab Go2 与 Shadow Hand 掌内转魔方实验"/>
</p>
<p align="center"><sub><b>图 2：</b>(a) IsaacLab Go2 在不同裁剪阈值下 FPO++ 与 ASPO 回报对比（ε=0.01 时为 2.71 倍）；(b) 20 主动自由度 Shadow Hand 多模态 BC 微调曲线（高斯 PPO 严重遗忘，Flow+ASPO 稳步提分至 16.18）；(c) 标准环境与 6 项物理扰动平均连续成功次数（7.53 vs. 2.77，达 2.72 倍）。</sub></p>

---

## 2. 面向 Sim2Real 的域随机化、延迟补偿与灵巧手抓握行为分析（`TwoArmBoxCleanup`）

### 2.1 14 项现实扰动评测、域随机化微调与零训练延迟跳步执行
- **14 项仿真抗扰动评测与域随机化微调：** 构建涵盖摩擦缩放（`0.2×`）、木盖质量放大（`5.0×`）、手臂与灵巧手刚度 $K_p$ 失配（`0.5× / 1.3×`）、执行器一阶低通滞后、`50 / 100 ms` 通信延迟、本体感知高斯噪声+回合恒定零偏、以及主相机/右腕相机 `24×24` 遮挡与整帧丢失的 14 项评测。标准 `FPO++` 对变重/变滑显著优于 BC，但极怕**主视角遮挡（跌至 `14.0%`）**与 **`100 ms` 控制延迟（跌至 `58.0%`）**。按 `20%` 无干扰 + `80%` 随机复合干扰微调后，**14 项工况平均成功率由 `42.1%`（BC）/ `72.0%`（标准 FPO++）提升至 `78.6%`**，主相机局部遮挡由 **`14.0%` 跃升至 `80.0%`**（学会在主视角受阻时依赖双腕相机协同定位）。
- **零训练动作序列跳步补偿与频率解耦（`6,000` 局对照）：** 针对 `100 ms`（2 步）通信延迟，直接跳过动作块前 2 步过期指令执行 `[2:16]`，**无需任何重训即可将成功率由约 `60%` 拉回 `95%–98%`**；进一步与同重规划周期的纯提频对照 `[0:14]` 严格对比证实：纯提频在 9/10 组延迟下反而掉分（均值 `-2.6% / -9.6%`），而相位对齐跳步 `[2:16]` **10/10 组全面胜出（平均净增 `+27.4%–29.0%`）**，在 **`100 ms` 延迟 + 时延抖动 + 相机 `15%` 丢帧**下仍达 **`86.0%–89.0%`**。

<p align="center">
  <img src="assets/figures/fig03_sim2real_robustness_and_latency.svg" width="100%" alt="Sim2Real 14 项扰动恢复与延迟跳步相位解耦"/>
</p>
<p align="center"><sub><b>图 3：</b>(a) 双臂扣木盒典型扰动与 14 项总均分对比（域随机化微调将总均分由 42.1% 提至 78.6%，主视角遮挡由 14% 升至 80%）；(b) 6 种延迟/丢帧工况下原始执行 [0:16]、同周期纯提频 [0:14] 与跳步相位对齐 [2:16] 对比（证实收益源于相位对齐，平均高出 +27.4%–29.0%）。</sub></p>

### 2.2 RL 微调前后的 24 自由度灵巧手抓握轨迹与协同 PCA 分析
分别采集 `Base BC`（成功率 `86%`，平均 `242.9` 步）与 `FPO++`（成功率 `98%`，平均 `192.9` 步）各 `50` 局完整关节与动作轨迹，按接近、接触抓握、抬起搬运三阶段定量拆解 RL 对灵巧手行为的改变：
- **抓握几何更稳固：** 手腕最低下探高度由 `0.909 m` 降至 **`0.885 m`（深探 `2.4 cm`）**；四指弯曲峰值由 `0.485 rad` 增至 **`0.613 rad`（闭合加深 `+26.4%`）**；最小手腕间距由 `0.327 m` 放宽至 **`0.359 m`（`+3.2 cm`）**，有效减少双手碰撞干涉。
- **左右手高度同步（反相失步压降 `7.5` 倍）：** 对双手 12 维手指动作做主成分分析（PCA），代表**双手同步合抱**的第 1 主成分（`PC1`）方差占比由 **`84.1%` 升至 `95.6%`**，且主方向夹角仅 **`0.71°`**（保留了人类示范的自然抓握姿势而非学出怪异动作）；代表**左右手一前一后不同步晃动**的第 2 主成分（`PC2`）由 **`14.3%` 压低至 `1.9%`（降低 `7.5` 倍**；24 维真实关节角 `PC2` 由 `10.9%` 降至 `2.1%`）。

<p align="center">
  <img src="assets/figures/fig04_dexterous_grasp_kinematics_pca.svg" width="100%" alt="24自由度灵巧手抓取轨迹与协同动作 PCA 分析"/>
</p>
<p align="center"><sub><b>图 4：</b>(a) 归一化任务进程中的手腕高度轨迹（FPO++ 下探深 2.4 cm）；(b) 四指平均闭合角轨迹（峰值加深 +26.4%）；(c) 12 维动作与 24 维关节角主成分分析（同步合抱 PC1 升至 95.6%，左右不同步 PC2 压降 7.5 倍至 1.9%）。</sub></p>

---

## 3. 视触觉强化学习、跨模态蒸馏与真机可部署传感验证（`TwoArmBoxCleanup`）

### 3.1 接触力学必要性分析（`mj_contactForce`）、视触觉融合与跨模态蒸馏
- **物理接触力诊断：** 调用 MuJoCo 原生 `mj_contactForce` 统计两只灵巧手 12 个解剖区域（各 5 指 + 掌心）受力发现：`FPO++` 在抬升木盖阶段的总法向合力达 BC 的 **`1.95` 倍（`224.6 N` vs. `115.3 N`）**，双手同时接触发力帧占比达 **`95.3%`**（BC 仅 `56.1%`），且抬升期有 **`55.2%–56.3%` 的帧切向/法向滑移比超过 `0.8`**，处于临近打滑边界，证实引入触觉与力矩反馈具有明确物理必要性。
- **零初始化残差触觉融合、非对称特权 Critic 与跨模态蒸馏（`3,600` 局评测）：** 提取 12 区 `108` 维接触特征与 `48` 维实时关节执行器力矩，在 7 项困难扰动场景对比不同训练与部署范式：
  - **仅训练时 Critic 见触觉与力矩：** 7 项扰动总均分最高（**`67.1%` vs. 纯视觉 RL `61.1%`**，遮挡+打滑由 `30.0%` 升至 `84.0%`），推理时无需部署触觉硬件。
  - **策略与 Critic 均见触觉（零初始化残差旁路）：** 综合均分 `65.7%`，在极端 **5 倍重载下拿到 `88.0%`**（远高于仅 Critic 见触觉的 `66.0%`）。
  - **跨模态轨迹蒸馏学生（纯视觉 / 视觉+仅力矩）：** 采样 300 条视触觉策略轨迹蒸馏得到的纯视觉学生（`63.1%`）与力矩学生（`60.3%`，在最杂乱的**“传感器噪声+漂移+延迟+打滑”场景拿全场第一 `84.0%`**）保留了教师 **`92%–96%`** 的抗扰性能，同时将**动作抖动（Jerk）降低 `4.2–6.8` 倍**。

<p align="center">
  <img src="assets/figures/fig05_visuotactile_rl_and_distillation.svg" width="100%" alt="接触力学分析、视触觉 RL 与跨模态蒸馏"/>
</p>
<p align="center"><sub><b>图 5：</b>(a) 抬升期接触合力（增至 1.95 倍）、双手发力占比（95.3%）与临近打滑帧比例；(b) 5 类视觉/视触觉/跨模态蒸馏方案在 7 项扰动均值与复合遮挡打滑下的成功率；(c) 跨模态蒸馏将动作急动度 Jerk 降低 4.2–6.8 倍。</sub></p>

### 3.2 同宽双分支 Critic 模态消融与去特权 6 档真机传感器对比
- **同宽 Critic 模态消融（3 种子，`11,200` 局）：** 固定纯视觉 Actor 与完全同宽的双分支 Critic 结构，7 项扰动均值呈严格单调递增且显著**超加性互补**：**`纯视觉 52.9% < 仅力矩 59.1% < 仅触觉 60.7% << 触觉+力矩联合 74.6%`**（4 项遮挡均值达 `65.3%`，超出两单模态增益之和 `+20.8%–+22.5%`；将无干扰锚点比例提至 `30%` 即可保持标准环境 `100.0%`）。
- **剥离仿真特权的 6 档真机传感器对比（3 种子，`8,100` 局）：** 彻底移除真机无法直接测得的**真实摩擦系数 $\mu$、目标物体 ID 与精确 3D 接触坐标**三项仿真特权信息，按真机硬件从简到繁构建 6 档传感配置蒸馏对比。结果显示**仅用 72 维法向+切向接触力信号（`70.4%`，遮挡+打滑 `82.7%`）即略优于含仿真特权信息的策略（`69.8%`）**，且在 `30N` 量程饱和+零漂退化下远比高维 `2×2` 阵列稳健（`80.7%` vs. `64.0%`）。

<p align="center">
  <img src="assets/figures/fig06_critic_modality_and_deployable_sensors.svg" width="100%" alt="3种子同宽 Critic 模态消融与 6 档去特权真机传感器对比"/>
</p>
<p align="center"><sub><b>图 6：</b>(a) 完全同宽 Critic 下的 3 种子模态消融（52.9% → 59.1% → 60.7% → 74.6%，触觉与力矩联合呈现显著超加性增益）；(b) 剥离摩擦系数、物体 ID 与精确 3D 坐标后的 6 档真机传感器规格对比（72 维法/切向力达 70.4%，优于特权基线 69.8% 且抗 30N 饱和零漂）。</sub></p>

---

## 4. 流策略预训练工程消融与 BC 收敛度对 RL 微调的影响（`PickPlaceCan`）

- **流匹配预测目标与骨干网络诊断：** 在 `PickPlaceCan` 任务中对比预测速度场 $u$、终点动作 $x_0$ 与噪声 $\epsilon$：相比原文预测速度场 $u$（零噪声/随机成功率 `92% / 46%`），**直接预测终点动作 $x_0$ 达 `96% / 96%`**（彻底消除随机采样掉点）；同时定位 `1D-UNet` 推理慢（`56–59 ms` vs. MLP `5.7 ms`）且收敛较慢的工程根因在于 **高达 `82.6%`（`74.6M / 90.3M`）的参数消耗在未池化视觉特征的条件调制层（FiLM）冗余映射**上。
- **BC 预训练收敛度是否限制 RL 提升空间：** 对比欠收敛 `1k` 步 BC 基座（`H=8` 随机采样 `28%`）与充分收敛 `6k` 步 BC 基座（随机采样 `60%`，动作分布收窄约 `3.1` 倍）在相同配置下的在线 `FPO++` 微调表现：充分收敛的 **`6k` 基座微调后成功率由 `(96.7% / 51.7%)` 升至 `(100.0% / 88.3%)`**，全面优于 `1k` 基座的 `(81.7% / 15.0%) → (86.7%–91.7% / 31.7%)`，证实充分收敛不仅不会丧失 RL 可塑性，反而提供更均衡的正负梯度比例。

<p align="center">
  <img src="assets/figures/fig07_flow_pretraining_and_plasticity.svg" width="100%" alt="流策略预训练目标、1D-UNet FiLM 参数冗余与 BC 收敛度可塑性分析"/>
</p>
<p align="center"><sub><b>图 7：</b>(a) 不同流匹配预测目标与增强方式对比（预测终点 x0 达 96%/96%）；(b) MLP 与 1D-UNet 参数构成拆解（UNet-128 中 82.6% 参数耗于 FiLM 层冗余）；(c) 6k 步充分收敛 BC 与 1k 步欠收敛 BC 的在线 RL 微调曲线对比（6k 基座零噪声达 100%、随机采样达 88.3%）。</sub></p>

---

## 5. 推理时重排序评估与 RL-to-BC 高频低抖动策略蒸馏

- **推理时 $Q$-Critic Best-of-$N$ 重排序的收益与性价比边界：** 不改原策略权重，离线训练双分支打分网络（观测与动作块各编码为 `256` 维融合）对并行生成的 $N$ 条候选动作择优执行：
  - 在 `TwoArmBoxCleanup` BC 上，单个直接回归打分器将随机采样从 `N=1` 的 **`41.25%` 提至 `N=32` 的 `72.50%`**（GPU 批量打分仅多花 `1 ms`，追平零噪声单次推理），但继续增至 `N=64 / 128` 时因抽到分布外怪异动作钻打分器估值漏洞而反跌回 **`51.25% / 52.50%`**（稀疏长回合下 IQL 估值衰减严重，仅 `46.25%`）。
  - 在 `TwoArmThreading` 精密穿针上，标准噪声 $\sigma_0=1.0$ 下所有打分器仅 `26%–38%`（任务早期打分 `AUC` 仅 `0.52–0.54` 接近盲猜）；真正有效的是将初始采样噪声调小至 $\sigma_0=0.25$，单次采样 `N=1` 即从 `37%` 升至 **`71.0%`**（叠加集成保守打分 `N=32` 达 `74.0%`，统计上不显著）。**综合表明离线多采样重排序性价比有限，确立了将核心算力投入策略蒸馏的技术路线。**
- **RL-to-BC 策略蒸馏解决真机抖动与高频闭环（`TwoArmThreading`）：** RL 微调出的穿针策略在 `H=16`（`20 Hz` 下连续开环 `0.8 s` 不纠偏）虽有约 `90%` 成功率，但动作急动度（Jerk）高达 `1.164`（真机易引发机械臂抽搐或撞飞细针），且直接切到真机所需的 **`H=8`（`0.4 s` 高频闭环）时成功率从 `89.0%` 暴跌至 `11.0%`**。筛选教师策略 `300` 条成功轨迹用模仿学习蒸馏学生策略后，**高频短步长（`H=8`）闭环成功率由 `11.0%` 跃升至 `89.0%`**，**动作抖动（Jerk）大幅降低 `9.3` 倍（`1.164 → 0.125`）**，且将 ODE 积分从 10 步压缩至 **2 步快速推理**时随机采样达 **`76.7%`**（反超 10 步教师的 `71.7%`）。

<p align="center">
  <img src="assets/figures/fig08_test_time_reranking_and_distillation.svg" width="100%" alt="推理时 Best-of-N 重排序评估与双臂穿针 RL-to-BC 策略蒸馏"/>
</p>
<p align="center"><sub><b>图 8：</b>(a) 扣木盒 Best-of-N 曲线（N=32 达 72.5%，N=64/128 出现估值过拟合回落）；(b) 双臂穿针采样温度缩放与重排序对比（调小噪声 σ=0.25 单次即达 71%）；(c) 双臂穿针 RL-to-BC 策略蒸馏（高频 H=8 成功率由 11% 提至 89.0%，动作抖动降 9.3 倍，2 步 ODE 推理达 76.7%）。</sub></p>

---

## 6. 仓库目录与一键复现

```text
DexFlow-RL/
├── index.html                             # 中英双语交互式项目学术主页（GitHub Pages）
├── README.md                              # 英文主文档
├── README_zh.md                           # 中文主文档（本文件）
├── assets/
│   ├── figures/                           # 8 张多子图学术矢量图（由原始实验数据脚本直接生成）
│   ├── clips/                             # 7 段压力测试实拍切片（遮挡恢复、100ms 跳步补偿、视触觉对比）
│   ├── demo_dexflow_rl.mp4                # 50秒项目总览演示视频
│   ├── success_vs_failure_comparison.mp4  # 39秒失败 vs. 恢复同屏对比视频
│   └── fig_success_vs_failure_grid.png    # 典型失败与恢复关键帧对比板
├── configs/
│   └── training_configs_master.json       # 各实验超参数与单卡等价配置汇总
├── docs/
│   ├── FINAL_REPORT.md                    # 完整数学推导与全量实验数据表
│   ├── CASE_STUDIES.md                    # 失败模式归因与针对性恢复路径分析
│   ├── ENVIRONMENT.md                     # 单卡 RTX 4090 环境配置、EGL 渲染与 IsaacLab 部署指南
│   ├── EXPERIMENTS.md                     # 各实验模块训练与评测命令行清单
│   └── REPO_ARCHITECTURE.md               # 代码模块架构与实现细节说明
├── extensions/                            # 核心算法与实验源码（共 81 个 Python / Bash 脚本，基于 fpo-control 扩展）
│   ├── finetune_online_rl_diag.py         # 流匹配在线 RL 训练器（含正/负优势拆分梯度与代理似然比实时探针）
│   ├── eval_track1_200ep.py               # 双臂穿针 200 局零噪声/随机双模态统一评测器
│   ├── sim2real_env.py                    # 14 项物理/刚度/滞后/延迟/噪声/多视角遮挡仿真扰动环境封装
│   ├── finetune_sim2real_dr.py            # 混合域随机化在线 RL 微调训练器
│   ├── eval_sim2real.py / eval_latency_decoupling.py # 14 项抗扰评测与动作块跳步相位 vs 重规划频率解耦评测
│   ├── analyze_inspire_kinematics.py      # 24 自由度因时灵巧手三阶段抓握运动学与 Santello 协同 PCA 分析
│   ├── audit_inspire_contacts.py          # MuJoCo 原生 mj_contactForce 12 解剖分区接触力与滑移比诊断
│   ├── tactile_env.py / tactile_policy.py # 108维接触+48维力矩封装、零初始化残差触觉融合网络与双分支特权 Critic
│   ├── finetune_visuotactile_rl.py        # 视触觉在线强化学习主训练器
│   ├── finetune_tactile_ablation.py / eval_tactile_ablation.py # 同宽双分支 Critic 3 种子模态消融训练与评测
│   ├── deployable_tactile_env.py / train_eval_deployable_tactile.py # 去仿真特权 6 档真机传感器环境与蒸馏评测
│   ├── distill_visuotactile_to_student.py # 视触觉教师到纯视觉/关节力矩学生的跨模态轨迹蒸馏
│   ├── pretrain_flow_bc_ext.py / probe_bc_plasticity.py # 流策略预测目标/骨干消融与 BC 收敛度可塑性探针
│   ├── q_critic_model.py / train_q_critic.py / eval_best_of_n.py # 双分支 Q-Critic 训练与并行 Best-of-N 重排序
│   ├── distill_rl_to_bc.py                # 双臂穿针 RL-to-BC 高频短步长（H=8）低抖动策略蒸馏
│   ├── train_isaaclab_diag.py             # IsaacLab 4096 并行足式（Go2 / G1）流策略 RL 训练与诊断
│   ├── track8_models.py / track8_pretrain_bc.py / track8_finetune_rl.py / track8_eval_robustness.py # 20-DoF Shadow Hand 全流程
│   └── generate_paper_figures.py / build_demo_videos.py # 零依赖学术矢量图表与对比视频自动化构建脚本
└── results/                               # 各实验原始 JSON / CSV / JSONL 评测记录
    └── SUMMARY_MASTER.{md,csv,json}       # 核心实验指标结构化汇总账本
```

```bash
# 从 results/ 原始实验数据一键重新生成全部 8 张 SVG 图表（纯 Python 标准库，< 2 秒）
python3 extensions/generate_paper_figures.py --repo_root .
```

完整的 MuJoCo / IsaacLab 环境安装与各实验训练评测命令见 [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) 与 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)。

---

## 致谢与引用

本项目基于开源 [**FPO++ (`amazon-far/fpo-control`)**](https://github.com/amazon-far/fpo-control) 代码库扩展实现，并依托 Robosuite、DexMimicGen、LeRobot、NVIDIA IsaacLab 与 RSL-RL 构建。
