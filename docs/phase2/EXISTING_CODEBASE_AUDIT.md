# Existing MedAgent-X Codebase Audit & Paper-to-Code Comparison

> **Preservation Policy:** Phase 1 modules in `src/` remain intact on branch `master`. Phase 2 replication and extensions live in `src/phase2/` and `configs/` with zero destructive deletions.

---

## 1. Existing Phase 1 Module Classification

| File / Module | Classification | Rationale |
| :--- | :---: | :--- |
| `src/io/nifti_handler.py` | **KEEP** | Clean, verified NIfTI I/O preserving affine/spacing. |
| `src/preprocessing/quality_checker.py` | **KEEP** | Verified 6-point pre-inference structural QA gate. |
| `src/preprocessing/normalizer.py` | **KEEP** | Verified foreground Z-score normalization utility. |
| `src/models/nnunet_wrapper.py` | **KEEP** | Independent `nnU-Net v2` baseline wrapper (verified `1.56–1.76 GB` VRAM across 16 cases). |
| `src/models/synthetic_segmenter.py` | **KEEP** | Fast PyTorch-free software test baseline. |
| `src/monitoring/hardware_monitor.py` | **KEEP** (extend in Phase 8) | Working VRAM/CPU/RAM/latency telemetry (primed in `a4406b3`). |
| `src/evaluation/metrics_calculator.py` | **KEEP** | Verified Dice, IoU, Precision, Recall, Specificity, cm³ volume; Phase 2 adds `HD95`, `ASSD`, `ECE`, `MCE`, `NLL`, `Brier` in `src/phase2/evaluation/`. |
| `src/uncertainty/uncertainty_map.py` | **KEEP** | Entropy from nnU-Net `.npz` softmax outputs; Phase 2 adds full MC-dropout Eqs. (7)–(10) in `src/phase2/uncertainty/`. |
| `src/coordinator/rule_coordinator.py` | **KEEP** | Deterministic Phase 1 orchestrator for `nnU-Net v2` baseline pipeline. |
| `src/explainability/slice_overlay.py` | **KEEP** | Verified tri-planar contour overlay visualizer. |
| `src/visualization/mri_3d_comparison.py` | **KEEP** | Dark-theme orthogonal slice comparisons. |
| `src/reporting/report_generator.py` | **KEEP** | Verified Markdown/JSON report generator (`e0675ac`). |
| `tests/test_core.py` | **KEEP** | 19/19 unit tests passing (`a4406b3`). |
| `docs/IMPLEMENTATION_PLAN.md` & `SERVER_TRAINING_AND_NOVELTY_PLAN.md` | **KEEP** | Preserved Phase 1 & server training references. |

---

## 2. Paper-to-Code Comparison (Original `AGENT-DIFF-X` vs. Phase 1 vs. Phase 2)

| Paper Component | Original `AGENT-DIFF-X` | Phase 1 MedAgent-X | Phase 2 (`src/phase2/`) Target |
| :--- | :--- | :--- | :--- |
| **Dual-Path 3D Encoder (CNN+SE+W-MSA)** | Table V (`[64..512]` / `[32..256]` / `[16..128]`) | Missing (uses pretrained `nnU-Net v2`) | **Implemented** (`agent_diff_x_backbone.py`) |
| **Transformer Bottleneck (MHSA+Cross-Attn+FiLM)** | Sec. III-E (`8/4/2` heads, FiLM SiLU) | Missing | **Implemented** (`agent_diff_x_backbone.py`) |
| **Skip-Connection Decoder + Optional Grad Checkpoint** | Sec. III-F (`TConv3d+SE+1x1x1`) | Missing | **Implemented** (`agent_diff_x_backbone.py`) |
| **Conditional Diffusion (DDPM/DDIM, Eqs. 1–6)** | Sec. III-G (`1000/200/50` steps) | Missing | **Implemented** (`diffusion_process.py`) |
| **MC-Dropout Uncertainty (Eqs. 7–10, `K=8/5/3`)** | Sec. III-H | Partial (softmax entropy only from 1 pass) | **Implemented** (`mc_uncertainty.py`, both Eq. 7 & true variance/BALD) |
| **SAC Controller MDP (Eqs. 11–16, Alg. 2)** | Sec. III-I | Missing (rule-based) | **Implemented** (`sac_controller.py`) |
| **Dynamic Resource Manager (Eqs. 17–19, Alg. 1)** | Sec. III-J | Partial (`HardwareMonitor` only) | **Implemented** (`resource_manager.py`) |
| **XAI (`Grad-CAM`, `LRP`, `SHAP`)** | Sec. III-K | Partial (tri-planar contours & entropy) | Planned / optional (`Grad-CAM` first; `SHAP` optional due to 3D cost) |
| **Novel Reliability Supervisor (`ACCEPT`/`REFINE`/`ESCALATE`)** | Not in paper | Binary `requires_human_review` flag | **Implemented** (`reliability_supervisor.py`) |
| **`nnU-Net v2` Baseline** | Cited only (`[32]`), not evaluated | Implemented & tested on 16 MAMA-MIA cases | Retained as **independent baseline** |
