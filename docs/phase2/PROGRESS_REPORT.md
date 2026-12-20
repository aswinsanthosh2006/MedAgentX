# MedAgent-X Phase 2 — Progress Report

> **Date:** 20 December 2026 | **Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`CC 8.6`, `BF16=True`, `5,161 MB` idle free VRAM), AMD Ryzen 5 7640HS (`6C/12T`), `15.19 GB` DDR5 (`1.94 GB` free during profiling), `781.82 GB` free on `F:\`.  
> **Phase 1 Preservation:** All Phase 1 modules, `tests/test_core.py` (`19/19`), commits (`cdc71ff`–`74f2699`), and MAMA-MIA results are 100% intact.

---

## 1. Milestones Completed

- **Milestone 1–2 (Paper & Hardware Audits):**
  - Read all 9 pages of `AGENT-DIFF-X` PDF (`10.1109/TCE.2026.3679956`): Figure 1, Tables I–IX, Eqs. (1)–(19), Algs. 1–2.
  - Documented critical defects: Kaggle URL (`uzairkhan45/breast-cancer-patients-mris`) is a 2D classification dataset with **no 3D volumes/masks**; Eq. (7) computes expected Bernoulli variance rather than true epistemic variance/BALD; Eq. (6) mixes $\hat{v}$ with $\epsilon_\theta$; Fig. 2 DSC axis conflicts with Table VII; wrong refs `[16]` & `[35]`; Algs. 1–2 typos.
  - Produced [ORIGINAL_PAPER_ANALYSIS.md](ORIGINAL_PAPER_ANALYSIS.md), [HARDWARE_AUDIT.md](HARDWARE_AUDIT.md).
- **Milestone 3–6 (Codebase, Literature, Novelty, nnU-Net Role):**
  - Produced [EXISTING_CODEBASE_AUDIT.md](EXISTING_CODEBASE_AUDIT.md), [LITERATURE_AND_NOVELTY.md](LITERATURE_AND_NOVELTY.md) (verified 2023–2026 DOIs/arXivs; selected Option A: `nnU-Net v2` as independent baseline).
- **Milestone 7–8 (Architecture & Portable Configs):**
  - Produced [ARCHITECTURE_AND_PROTOCOL.md](ARCHITECTURE_AND_PROTOCOL.md) and 3 portable configs: `configs/agent_diff_x_tier1_rtx3090.yaml`, `configs/agent_diff_x_tier2_rtx3050_dev.yaml`, `configs/agent_diff_x_tier3_edge.yaml`.
- **Milestone 9 (Modular Phase 2 Implementation in `src/phase2/`):**
  - `src/phase2/models/agent_diff_x_backbone.py` — Dual-path 3D encoder (CNN + SE ratio 16 + W-MSA) + Transformer bottleneck (MHSA + Cross-Attn + FiLM SiLU) + skip decoder + optional gradient checkpointing.
  - `src/phase2/diffusion/diffusion_process.py` — Cosine schedule (`cosine_paper_raw` / `cosine_offset`), Eqs. (1)–(6), DDPM & DDIM, composite loss $\mathcal{L}_{\text{diff}}$.
  - `src/phase2/uncertainty/mc_uncertainty.py` — MC-dropout Eqs. (7)–(10) **plus** true epistemic variance & BALD (labeled separately).
  - `src/phase2/controller/sac_controller.py` — Full SAC actor, twin critics, target critics, replay buffer, auto-tuned $\alpha$, Eqs. (11)–(16), Alg. 2.
  - `src/phase2/resource_manager/resource_manager.py` — Runtime hardware detector + Eqs. (17)–(19) capped-simplex ROI allocator.
  - `src/phase2/reliability/reliability_supervisor.py` — Novel extension: multi-signal $D(x)$, 3-way `ACCEPT`/`REFINE`/`ESCALATE_HUMAN`, `ECE`/`MCE`/`NLL`/`Brier`.
- **Milestone 10 (Unit Tests & Empirical RTX 3050 Profiling):**
  - `tests/test_phase2.py`: **6/6 tests PASSED** in `5.164 s`.
  - `scripts/profile_phase2_rtx3050.py`: Saved to `outputs/phase2_profile/rtx3050_profile.json`.

---

## 2. Measured RTX 3050 6 GB Profile (`outputs/phase2_profile/rtx3050_profile.json`)

| Config | Spatial | Precision | Mode | Params (Measured vs. Paper Table V) | Latency (1 step) | Peak Alloc VRAM | Peak Reserved VRAM | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Tier3_32_fp32_train` | `32^3` | `fp32` | Train (ckpt) | **`1.944M`** vs `0.6M` | `2436.25 ms` *(incl. warmup)* | **`55.92 MB`** | `90.0 MB` | **OK** |
| `Tier2_64_bf16_ckpt_train` | `64^3` | `bf16` | Train (ckpt) | **`7.755M`** vs `2.1M` | `1613.59 ms` | **`335.66 MB`** | `542.0 MB` | **OK** |
| `Tier2_64_fp16_eval` | `64^3` | `fp16` | Eval | **`7.755M`** vs `2.1M` | `992.01 ms` | **`221.65 MB`** | `250.0 MB` | **OK** |
| `Tier1_128_bf16_ckpt_eval` | `128^3` | `bf16` | Eval (ckpt) | **`30.982M`** vs `7.8M` | `889.12 ms` | **`2717.08 MB`** | `3036.0 MB` | **OK** |

### Key Discovery: Parameter-Count Discrepancy vs. Table V
Our standard 2-conv `3×3×3` residual-block implementation yields `~3.7–4.0×` more parameters than Table V reports (`1.944M` vs `0.6M`, `7.755M` vs `2.1M`, `30.982M` vs `7.8M`). This indicates the paper likely used single-conv or depthwise-separable blocks, or misreported its 3D conv parameter count. Even at `7.755M` (Tier 2), training on RTX 3050 6 GB uses only **`335.66 MB` allocated VRAM** (`542 MB` reserved) with BF16 + gradient checkpointing!

---

## 3. Next Steps (Remaining for Milestones 10–12)

1. Build lazy MAMA-MIA 3D patch `DataLoader` (keeping host RAM usage `<1.5 GB`) and run small-scale Tier 2 (`64^3`, `bs=1`, `accum=8`) dev training sanity loop on RTX 3050.
2. Add `HD95`/`ASSD` and Risk-Coverage curve utilities in `src/phase2/evaluation/` and connect `SACController` + `ReliabilitySupervisor` into an end-to-end Algorithm 1 inference script.
3. Run patient-level CV calibration on MAMA-MIA (`Phase 5` for both Phase 1 `nnU-Net v2` and Phase 2 `AGENT-DIFF-X`).
4. Migrate to higher-VRAM GPU (**RTX 3090 24 GB** or **College Quadro GV100 32 GB** once `llama-server` PID `1648` is freed) using `configs/agent_diff_x_tier1_rtx3090.yaml` for full 150-epoch training & baseline comparisons.
