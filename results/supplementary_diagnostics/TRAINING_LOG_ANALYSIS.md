# Supplementary Training Log & Curve Analysis (All Tracks)

本报告对项目中未上传至 W&B（或仅部分同步）的本地原始训练日志（`aspo_diag.jsonl`、`train_metrics.jsonl`、`track6_diag.jsonl`、`train_diagnostics.json`、`distill_results.json` 与 `*_gpu.csv`）进行二次深度挖掘，聚焦此前 [FINAL_REPORT.md](../../docs/FINAL_REPORT.md) 未充分展开的二阶训练动力学信号。

对应补充矢量诊断图：
- [fig01_threading_rl_and_trust_region.svg](../../assets/figures/fig01_threading_rl_and_trust_region.svg)
- [fig07_flow_pretraining_and_plasticity.svg](../../assets/figures/fig07_flow_pretraining_and_plasticity.svg)

---

## 1. Track 1（`TwoArmThreading`）：Critic 解释方差、梯度方向分离与 Ratio 尾部爆炸

基于 `results/track1_threading_{fpo++,vanilla_fpo,aspo}_s0/aspo_diag.jsonl`：

| 指标 | `FPO++` (150 iters) | `Vanilla FPO` (150 iters) | `ASPO` (50 iters) |
|---|---:|---:|---:|
| `explained_var` (iter 1..50 / 51..100 / 101..150) | `0.231 → 0.460 → 0.533` (peak `0.611`) | `0.243 → 0.378 → 0.392` (peak `0.537`) | `0.216` (last `0.262`) |
| `diag/grad_cos_pos_neg` (mean / final) | **`-0.084` / `-0.362`** (min `-0.426`) | `+0.042` / `-0.064` | **`+0.221` / `+0.226`** |
| `diag/pos_ratio_max` (mean / max) | `1.100` / `1.297` | **`2.706` / `10.456`** | `1.087` / `1.147` |
| `diag/neg_ratio_min` (mean / min) | `0.912` / `0.882` | **`0.402` / `0.156`** | `0.912` / `0.839` |
| `clipfrac` (mean) | `46.7%` (iter 101..150 降至 `32.7%/38.2%`) | **`86.2%`** (后期仍 `82.8%`) | `19.1%` |
| `diag/cfm_delta_abs` (mean) | `0.0121` | **`0.0838` (`6.9×`)** | `0.0088` |

**核心新发现：**
1. **Actor 噪声反噬 Critic 学习（`explained_var` 分化）：** 前 50 轮两者 Critic 水平接近（`0.231` vs `0.243`），但 50 轮之后 `FPO++` 持续爬升至 `0.533`，而 `Vanilla FPO` 停滞在 `0.392`（`-0.141` 差距）。高频振荡的策略更新破坏了价值函数拟合的分布平稳性。
2. **正负优势梯度方向分离度（`diag/grad_cos_pos_neg`）：** `FPO++` 到训练后期演化出强烈的负余弦（`-0.362`），说明好动作与坏动作的更新方向干净分离；`ASPO` 锁死在 `+0.221`（正负梯度同向拉扯、相互抵消）。
3. **极端 Ratio 尾部与梯度比值奇异点：** `Vanilla FPO` 在第 4 轮就出现 `pos_ratio_max = 10.456`，多轮正优势梯度接近于零导致 `grad_neg_to_pos_ratio` 飙升（如 iter 2/23）。

---

## 2. Track 2B（`TwoArmBoxCleanup` Sim2Real DR）：复合物理+视觉扰动下的 Critic 恢复曲线

基于 `results/track2b_boxcleanup_sim2real_dr_s0/aspo_diag.jsonl`（iter 21..35）：
- 开启强 Domain Randomization + 多视角随机 Dropout 后，`explained_var` 从 iter 21 的 `0.6848` 快速爬升至 **iter 28 的峰值 `0.8388`**（`v_loss` 从 `0.0076` 降至 `0.0049`），同时 `train_sr` 从 `38.8%` 升至 `61.1%`。
- 到 iter 34–35 时，`explained_var` 小幅回落到 `0.7329`（`v_loss` 回升至 `0.0070`），`eval_zero_sr` 也微降（`0.689 → 0.644`），但 `eval_random_sr` 仍创新高（`0.622`）——提示在强 DR 噪声下进一步延长微调可能需要配合 Critic 隐层正则化或略降 Critic LR。

---

## 3. Track 3A & 3B（Chunk-Level $Q$-Critic）：40/80 Epoch 轨迹揭示过拟合与选模偏差

基于 `results/track3*/critic_*/train_diagnostics.json` 的完整 `history`：
1. **MC Critic 的“U 型”黄金早停窗（Epoch 3–4）：**
   - Track 3A `Single_MSE_Q`：`val_mse` 在 Epoch 4 触底（`0.0552`），随后 `train_q_loss` 降至 `0.00188` 但 `val_mse` 恶化至 `0.0714`（过拟合），`val_auroc_early` 从 `0.606` 掉回 `0.556`。
   - **Track 3B `Single_MSE_Q` 选模失误诊断：** 其 `val_mse` 最低点实际在 **Epoch 3（`0.0593`）**，但原脚本按 `val_spearman_mc` 选了 **Epoch 9（`val_mse = 0.0748`）**，此时 `val_pred_std` 已膨胀至 `0.2016`（vs Ensemble Epoch 4 的 `0.0890`），直接诱发 Best-of-$N$ 值过估计退化。
2. **IQL Expectile 动作灵敏度坍缩轨迹：**
   - Track 3A `Ensemble_K5_IQL` 在 80 个 epoch 中，`val_pred_mean` 从 `0.301` 萎缩到 `0.0457`（目标均值 `0.1825`），`val_action_sensitivity_ratio` 从 `0.961` 一路暴跌到 **`0.1785`**，定量解释了稀疏奖励 43-chunk 长程 TD 回传的信号衰减。
3. **Track 3B 早期可观测性硬上限：**
   - 全部 40 个 epoch 中，`val_auroc_early` 始终徘徊在 `0.495–0.534`（接近随机猜测），证明限制穿针 Best-of-$N$ 的根本瓶颈是 `84×84` 图像对初期毫米级对准的物理不可观测性。

---

## 4. Track 5A / 5B / 5C（生成式 IL、可塑性与蒸馏）：Loss 与 Eval SR 的背离

1. **Track 5A（`Can` IL 消融，`train_metrics.jsonl`）：**
   - **`x0/x0 + aug` 早停拐点：** `loss` 从 `6.70` 降至 `step 5000` 的 `0.739`（`step 6000` 为 `0.887`），`grad_norm` 最低且最稳（`4.78–5.41`），但 Eval SR 在 `step 3000` 达到峰值 **`96% / 96%`** 后，到 `step 6000` 回落至 `82% / 84%`——说明 `x0` 直接回归目标在多模态数据上过久训练会发生均值坍缩/过拟合，`3k` 步是最佳早停点。
   - **视觉过拟合反例：** `can_mlp_u_noaug` 的最终训练 loss（`2.942`）显著低于 `can_mlp_u_aug`（`4.231`），但 Zero Eval SR 反而低 `14%`（`76%` vs `90%`）。
2. **Track 5B（`Can` 可塑性）：**
   - 收敛 BC（`step_6000`）进入在线 FPO++ 后，平均 `actor_grad_norm_mean` 达到 `0.933`（是 `step_1000` `0.317` 的 **`2.94×`**），参数漂移几乎相同（`1.439` vs `1.474`），且 Critic `explained_var` 更快达到 **`0.905`**（峰值 `0.916` vs `0.823`），彻底证伪“收敛 BC 丧失可塑性”。
3. **Track 5C（`TwoArmThreading` RL→BC 蒸馏，`distill_results.json`）：**
   - `Student_BCInit_UnfrozenViT` 第 1 步初始 CFM loss 更低（`9.865` vs `12.268`），但 3,000 步后收敛更差（`6.593` vs `Student_FPOInit_UnfrozenViT` `6.445`），`H=16` Zero SR 更是低了 `14%`（`67%` vs `81%`）——说明以 RL 微调后的策略初始化蒸馏学生网络具备更好的表征基底。

---

## 5. Track 6（Isaac Lab）与跨范式硬件瓶颈（`*_gpu.csv`）

1. **Track 6 `surrogate_loss` 与截断梯度相变（`track6_diag.jsonl`）：**
   - `go2_ppo_eps005_600_s0` 全程 `surrogate_loss` 保持纯负（`-0.00277` 至 `-0.00144`），`v_loss` 平滑降到 `0.0019`。
   - `go2_aspo_eps005_1000_s0` 与 `g1_loco_aspo_600_s0` 的 `surrogate_loss` 分别冲高至 `+0.0105` 与 `+0.0220`（ASPO 二次罚项主导了目标函数）；而 `go2_aspo_eps001_600_s0` 的 `v_loss` 全程卡死在 `0.012–0.014`（比对照组高 `7×`），回报崩溃 `-76%`。
   - 注：`track6_diag.jsonl` 中的 `kl_mean` 在 4 组实验中均为 `0.0`（上游 runner 未启用独立 KL 计算）。
2. **跨范式 GPU 利用率实测审计：**
   - **Track 5B（MuJoCo CPU 仿真 + GPU RL）：** RTX 4090 平均利用率仅 **`8.32%`**（峰值 `74%`，显存峰值 `12.1 GiB`）——超过 91% 的时间 GPU 在等待 CPU 物理/渲染步进。
   - **Track 5A（RAM-Cached 图像监督训练）：** 平均利用率 **`21.16%`**（峰值 `78%`，显存峰值 `11.7 GiB`）。
   - **Track 6（Isaac Lab 4,096 GPU 并行环境）：** 平均利用率跃升至 **`74.33%`**（峰值 **`97%`**，显存峰值 `19.5 GiB`），彻底消除了 CPU-GPU 同步等待瓶颈。
