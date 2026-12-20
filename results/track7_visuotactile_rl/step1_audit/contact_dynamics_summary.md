# Track 7 Step 1 — MuJoCo 24-DoF Inspire Hand Contact Dynamics Audit (`TwoArmBoxCleanup`)

## 1. Ground-Truth MuJoCo Geom Mapping
- Total geoms: `209` | Total bodies: `78`
- Palm reference bodies: Right = `gripper0_right_r_palm` (id=16), Left = `gripper1_right_l_palm` (id=51)
- Task-object collision geoms (`7`):
  - `gid=195` `box_obj_base` (body=`box_obj_root`, mass=156.1kg, fric=[1.0, 0.005, 0.0001], ct=1, ca=1)
  - `gid=197` `box_obj_wall0` (body=`box_obj_root`, mass=156.1kg, fric=[1.0, 0.005, 0.0001], ct=1, ca=1)
  - `gid=199` `box_obj_wall1` (body=`box_obj_root`, mass=156.1kg, fric=[1.0, 0.005, 0.0001], ct=1, ca=1)
  - `gid=201` `box_obj_wall2` (body=`box_obj_root`, mass=156.1kg, fric=[1.0, 0.005, 0.0001], ct=1, ca=1)
  - `gid=203` `box_obj_wall3` (body=`box_obj_root`, mass=156.1kg, fric=[1.0, 0.005, 0.0001], ct=1, ca=1)
  - `gid=205` `lid_obj_box_1_g0` (body=`lid_obj_box_1_main`, mass=0.09kg, fric=[1.0, 0.005, 0.0001], ct=1, ca=1)
  - `gid=207` `lid_obj_box_2_g0` (body=`lid_obj_box_2_main`, mass=0.375kg, fric=[1.0, 0.005, 0.0001], ct=1, ca=1)
- Inspire Hand 12-Slot Collision Geom Count:
  - `R_thumb `: `4` collision geoms (ids=[78, 80, 82, 84])
  - `R_index `: `2` collision geoms (ids=[86, 88])
  - `R_middle`: `2` collision geoms (ids=[90, 92])
  - `R_ring  `: `2` collision geoms (ids=[94, 96])
  - `R_pinky `: `2` collision geoms (ids=[98, 100])
  - `R_palm  `: `1` collision geoms (ids=[76])
  - `L_thumb `: `4` collision geoms (ids=[167, 169, 171, 173])
  - `L_index `: `2` collision geoms (ids=[175, 177])
  - `L_middle`: `2` collision geoms (ids=[179, 181])
  - `L_ring  `: `2` collision geoms (ids=[183, 185])
  - `L_pinky `: `2` collision geoms (ids=[187, 189])
  - `L_palm  `: `1` collision geoms (ids=[165])

## 2. Independent Rollout Contact Dynamics: `Base BC (EMA, H=8)` vs. `Nominal FPO++ (960k, H=16)` (50 eps each, unpaired initial states)
- **Base BC:** SR = `68.0% +/- 6.6%`, AvgLen = `271.9`
- **FPO++ 960k:** SR = `100.0% +/- 0.0%`, AvgLen = `187.1`

| Phase | Policy | Total $f_n$ (N) | R / L $f_n$ (N) | Active Slots | Both-Hands Contact | Force Symmetry | Slip Ratio | High-Slip (>0.8) | Finger `|qfrc|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `approach` | Base BC | `19.24` | `11.54 / 7.70` | `1.14` | `19.0%` | `0.538` | `0.793` | `62.3%` | `0.1233` |
| `approach` | FPO++ 960k | `0.56` | `0.51 / 0.04` | `0.07` | `0.2%` | `0.045` | `0.942` | `90.0%` | `0.0824` |
| `contact_grasp` | Base BC | `115.32` | `73.33 / 41.99` | `5.44` | `80.2%` | `0.630` | `0.753` | `55.4%` | `0.3419` |
| `contact_grasp` | FPO++ 960k | `98.26` | `58.81 / 39.45` | `6.06` | `75.0%` | `0.661` | `0.777` | `57.4%` | `0.4715` |
| `bimanual_lift` | Base BC | `115.33` | `76.54 / 38.79` | `4.70` | `56.1%` | `0.551` | `0.713` | `47.5%` | `0.2516` |
| `bimanual_lift` | FPO++ 960k | `224.60` | `144.05 / 80.55` | `7.85` | `95.3%` | `0.645` | `0.773` | `55.2%` | `0.5154` |
| `full_episode` | Base BC | `81.58` | `52.75 / 28.83` | `3.67` | `50.3%` | `0.584` | `0.739` | `52.6%` | `0.2336` |
| `full_episode` | FPO++ 960k | `107.69` | `67.86 / 39.83` | `4.57` | `55.6%` | `0.638` | `0.775` | `56.3%` | `0.3494` |

## 3. Empirical Contact Signal Percentiles (For Step 2 Normalization Calibration)
| Signal (FPO++ 960k) | p50 | p90 | p95 | p99 | max |
|---|---:|---:|---:|---:|---:|
| `active_slot_fn_N` | `16.126` | `52.1294` | `70.3455` | `102.9124` | `176.5209` |
| `active_slot_ft_N` | `11.5289` | `39.9516` | `52.3134` | `77.6335` | `154.5274` |
| `active_slot_slip_ratio` | `0.8648` | `1.0` | `1.0` | `1.0` | `1.0` |
| `active_local_pos_abs_m` | `0.0611` | `0.1277` | `0.1352` | `0.1502` | `0.1816` |
| `finger_qfrc_abs_Nm` | `0.1713` | `0.945` | `1.1443` | `1.6293` | `4.3083` |
