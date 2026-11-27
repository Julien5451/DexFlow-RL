# Track 4 — 24-DoF Bimanual Inspire Hand Kinematics, Wrist-vs-Finger RL Drift & Synergy PCA (`TwoArmBoxCleanup`)

Zero-training post-hoc kinematic analysis comparing **`Base BC (EMA, H=8)`** vs. **`FPO++ (step_960000, H=16)`** (`zero_sampling=True`).

## 1. Rollout Performance Summary
- **Base BC (`H=8`):** SR = **86.0%** (43/50) | AvgLen = `242.9` | Total steps = `12145`
- **FPO++ (`H=16`):** SR = **98.0%** (49/50) | AvgLen = `192.9` | Total steps = `9643`

## 2. Counterfactual State-Matched Policy Drift (`||a_FPO(s_t) - a_BC(s_t)||` at Identical Observations)

| Manipulation Phase | Wrist All `L2` (12D) | Fingers All `L2` (12D) | Wrist Pos `RMS` (6D) | Wrist Rot `RMS` (6D) | 4-Finger Flex `RMS` (8D) | Thumb Flex `RMS` (2D) | Thumb Opp `RMS` (2D) | Finger/Wrist `L2` Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1: Approach (`u ∈ [0.00, 0.35)`) | 0.2887 | 0.2217 | 0.1191 | 0.0256 | 0.0796 | 0.0334 | 0.0000 | **0.77×** |
| Phase 2: Contact / Grasp (`u ∈ [0.35, 0.65)`) | 0.3457 | 0.2890 | 0.1435 | 0.0247 | 0.1044 | 0.0348 | 0.0000 | **0.84×** |
| Phase 3: Bimanual Lift (`u ∈ [0.65, 1.00]`) | 0.4390 | 0.4371 | 0.1811 | 0.0355 | 0.1623 | 0.0509 | 0.0000 | **1.00×** |

## 3. Postural Hand Synergy PCA (`Santello et al.`)

| Space | Policy | PC1 Var (%) | PC2 Var (%) | PC1+PC2 Cum (%) | PC3 Var (%) | Effective Dim (PR) | Subspace Angle (Top-2 PCs) |
|---|---|---:|---:|---:|---:|---:|---:|
| 6-DoF Single-Hand Action (pooled L+R) | `Base BC` | 96.3% | 2.8% | 99.1% | 0.5% | `1.08` | [0.6, 10.76]° |
| 6-DoF Single-Hand Action (pooled L+R) | `FPO++` | 94.5% | 3.6% | 98.1% | 0.9% | `1.12` | — |
| 12-DoF Bimanual Finger Action | `Base BC` | 84.1% | 14.3% | 98.4% | 0.8% | `1.38` | [0.71, 23.84]° |
| 12-DoF Bimanual Finger Action | `FPO++` | 95.6% | 1.9% | 97.5% | 0.7% | `1.09` | — |
| 24-DoF Physical Finger `qpos` | `Base BC` | 83.4% | 10.9% | 94.3% | 1.9% | `1.41` | [3.04, 83.25]° |
| 24-DoF Physical Finger `qpos` | `FPO++` | 94.3% | 2.1% | 96.4% | 1.4% | `1.12` | — |

### Single-Hand 6-DoF Action PC1 / PC2 Loadings
- **Base BC PC1:** `{'pinky_flex': 0.4279, 'ring_flex': 0.5558, 'middle_flex': 0.5556, 'index_flex': 0.4373, 'thumb_flex': 0.0893, 'thumb_opp': 0.0}`
- **Base BC PC2:** `{'pinky_flex': 0.5564, 'ring_flex': 0.0232, 'middle_flex': -0.1725, 'index_flex': -0.4875, 'thumb_flex': 0.6499, 'thumb_opp': 0.0}`
- **FPO++   PC1:** `{'pinky_flex': 0.4291, 'ring_flex': 0.5467, 'middle_flex': 0.5584, 'index_flex': 0.444, 'thumb_flex': 0.0893, 'thumb_opp': 0.0}`
- **FPO++   PC2:** `{'pinky_flex': 0.5963, 'ring_flex': 0.0406, 'middle_flex': -0.1053, 'index_flex': -0.599, 'thumb_flex': 0.5224, 'thumb_opp': 0.0}`
