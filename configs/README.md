# Training & Evaluation Configurations (`configs/`)

This directory consolidates the exact, audit-verified hyperparameters, Domain Randomization (DR) specs, and evaluation protocols for **Phase B**, **Tracks 1–8**, **Audit-Clean Reruns**, and **P0 Follow-Up Ablations** in [`training_configs_master.json`](training_configs_master.json).

Per-run serialized snapshots generated directly by our training scripts are also preserved inside [`../results/`](../results/):
- Track 2B Sim2Real DR spec: [`../results/track2b_boxcleanup_sim2real_dr_s0/sim2real_dr_spec.json`](../results/track2b_boxcleanup_sim2real_dr_s0/sim2real_dr_spec.json)
- Track 7 Audit-Clean RL configs (Arms A / B / C):
  - [`../results/track7_visuotactile_audit_clean/armA_vision_dr/track7_config.json`](../results/track7_visuotactile_audit_clean/armA_vision_dr/track7_config.json)
  - [`../results/track7_visuotactile_audit_clean/armB_asym_critic/track7_config.json`](../results/track7_visuotactile_audit_clean/armB_asym_critic/track7_config.json)
  - [`../results/track7_visuotactile_audit_clean/armC_visuotactile_dr/track7_config.json`](../results/track7_visuotactile_audit_clean/armC_visuotactile_dr/track7_config.json)
- Full CLI launch commands and smoke-test instructions: [`../docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md) and [`../docs/P0_FOLLOWUP_EXPERIMENTS.md`](../docs/P0_FOLLOWUP_EXPERIMENTS.md).
