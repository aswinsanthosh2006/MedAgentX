# Phase 2 Architecture, Migration Guide & Experimental Protocol

---

## 1. Modular Phase 2 Architecture (`src/phase2/`)

Phase 2 cleanly separates **faithful `AGENT-DIFF-X` replication** from our **novel reliability-aware extension**:

```text
configs/
  agent_diff_x_tier1_rtx3090.yaml      # Paper Tier 1 (128^3, [64..512], 8 heads, T=1000, K=8)
  agent_diff_x_tier2_rtx3050_dev.yaml  # RTX 3050 6GB Dev (Tier 2: 64^3, [32..256], 4 heads, T=200, K=5)
  agent_diff_x_tier3_edge.yaml         # Paper Tier 3 (32^3, [16..128], 2 heads, T=50, K=3)
src/phase2/
  models/agent_diff_x_backbone.py      # Dual-Path 3D Encoder + Transformer Bottleneck + Decoder
  diffusion/diffusion_process.py       # Eqs. (1)-(6): Cosine schedule, DDPM, DDIM, L_diff
  uncertainty/mc_uncertainty.py        # Eqs. (7)-(10): Paper Eq.7 + true variance/BALD + U_struct + U_bnd
  controller/sac_controller.py         # Eqs. (11)-(16), Alg. 2: SAC actor, twin critics, replay buffer
  resource_manager/resource_manager.py # Eqs. (17)-(19), Alg. 1: Capped-simplex ROI allocation
  reliability/reliability_supervisor.py# NOVEL EXTENSION: D(x), 3-way ACCEPT/REFINE/ESCALATE, ECE/MCE/NLL/Brier
tests/test_phase2.py                   # Shape, grad, diffusion, uncertainty, SAC, simplex, reliability tests
scripts/profile_phase2_rtx3050.py      # Measured RTX 3050 6GB VRAM/latency/param profiler
```

### Exact Distinction Between Engineering Optimizations vs. Methodological Changes
- **Reproduction-Compatible Engineering Optimizations:** AMP (`FP16`/`BF16`), gradient accumulation (`bs=1, accum=8` for effective batch size `8`), gradient checkpointing, lazy NIfTI loading, sequential inference.
- **Methodological Modifications (Explicitly Logged):** Running Tier 2 (`64^3, [32..256]`) instead of Tier 1 (`128^3, [64..512]`) on RTX 3050 6 GB; using **MAMA-MIA** instead of the mask-less Kaggle URL; optional BALD/variance epistemic correction vs. paper Eq. (7); novel 3-way `ReliabilitySupervisor`.

---

## 2. Experimental Protocol (Future Full-Scale Phase B on RTX 3090 / GV100)

- **Primary Benchmark:** Official MAMA-MIA `train_test_splits.csv` (`1,198` `train_split` / `306` `test_split`, `100%` of test cases have `_0000`, `_0001`, `_0002` + expert GT).
- **Baselines:** `UNet`, `TransUNet`, `SwinUNet`, `Diff-UNet`, and **independent `nnU-Net v2`** on the identical 306-case `test_split`.
- **Ablation Ladder:** (1) `AGENT-DIFF-X` faithful replication → (2) + true epistemic BALD/variance → (3) + multi-signal $D(x)$ → (4) + reliability-guided adaptive refinement → (5) + 3-way `ReliabilitySupervisor` (`ACCEPT`/`REFINE`/`ESCALATE`) → (6) Full proposed framework.
- **Metrics:**
  - *Segmentation:* DSC, IoU, HD95, ASSD.
  - *Calibration/Uncertainty:* ECE, MCE, NLL, Brier, calibration curves.
  - *Efficiency:* Latency (s), Peak Allocated/Reserved VRAM (MB), FLOPs, Power (W where measurable), Model size.
  - *Reliability:* Risk-coverage AUC, error-detection sensitivity (`Dice < 0.70`), false-alarm rate.
  - *Robustness:* Gaussian noise, contrast attenuation, cross-cohort domain shift (`DUKE` / `ISPY1` / `ISPY2` / `NACT`).

---

## 3. RTX 3090 24 GB / College Quadro GV100 32 GB Migration Guide

1. Clone/sync repository `F:\Medagentx` (same branch, commit hash, seeds, and `train_test_splits.csv`).
2. Verify GPU with `nvidia-smi` (on the college GV100 server, confirm `llama-server` PID `1648` is freed or use a dedicated GPU) and `torch.cuda.is_available()`.
3. Switch config from `configs/agent_diff_x_tier2_rtx3050_dev.yaml` → `configs/agent_diff_x_tier1_rtx3090.yaml` — **zero code changes required**.
4. Profile Tier 1 (`128^3`, `bs=2`, `grad_accum=4`) with `scripts/profile_phase2_rtx3050.py` before launching the 150-epoch run.
5. Note: Never claim Tier 2 dev runs on RTX 3050 reproduce Table VII Tier 1 results.
