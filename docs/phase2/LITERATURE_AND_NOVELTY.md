# Literature Review, Novelty Matrix & nnU-Net Role Analysis

---

## 1. Verified Literature Review (2023–2026)

| Title / Framework | Authors & Year | Venue / ID | Relevance to MedAgent-X Phase 2 |
| :--- | :--- | :--- | :--- |
| **AGENT-DIFF-X** | Prakash et al. (2026) | *IEEE TCE*, `10.1109/TCE.2026.3679956` | Primary replication target (dual-path diffusion + SAC + MC uncertainty + capped-simplex manager). |
| **Diff-UNet** | Xing et al. (2023 / 2025) | `arXiv:2303.10326` / *MedIA* `10.1016/j.media.2025.103654` | Diffusion-embedded 3D volumetric segmentation baseline. |
| **BerDiff** | Chen, Wang, Shan (2023) | MICCAI / `arXiv:2304.04429` | Conditional Bernoulli diffusion for discrete binary masks + uncertainty. |
| **HiDiff** | Chen et al. (2024) | *IEEE TMI* `10.1109/TMI.2024.3424471` / `arXiv:2407.03548` | Hybrid discriminative segmentor + fast diffusion refiner. |
| **MedSegDiff / V2** | Wu et al. (2022–2023) | `arXiv:2211.00611` / `arXiv:2301.11798` | Foundational diffusion medical segmentation + transformer conditioning. |
| **Ambiguous Med. Seg. via Diffusion** | Rahman et al. (2023) | CVPR 2023, pp. 11536–11546 | Collective insights across stochastic diffusion samples. |
| **nnU-Net** | Isensee et al. (2021) | *Nature Methods* `10.1038/s41592-020-01008-z` | Self-configuring 3D segmentation standard (independent strong baseline). |
| **MAMA-MIA Benchmark** | Garrucho et al. (2024/2025) | Synapse / Multi-center DCE-MRI (`1,506` cases) | Harmonized 3D breast DCE-MRI benchmark (`DUKE`, `ISPY1`, `ISPY2`, `NACT`) with expert masks & `train_test_splits.csv`. |
| **Spatially-Adaptive Conformal Prediction** | Recent 2024–2026 CP literature | OpenReview / PMLR / MICCAI | Highlights distance-weighted / region-adaptive uncertainty calibration & selective prediction. |

---

## 2. Novelty Matrix (Honest Assessment)

| Proposed Contribution | Status vs. Literature | Value | Assessment |
| :--- | :---: | :---: | :--- |
| Reproducing `AGENT-DIFF-X` | **Established** | Baseline | Scientific fidelity + first reproducible open implementation auditing all paper gaps/typos. |
| **Eq. (7) Epistemic Correction** (`Var`/BALD vs `mean(p*(1-p))`) | **Potentially novel audit / Incremental method** | High | Directly corrects a mathematical flaw in the reference paper with controlled ablation. |
| **Reliability-Guided 3-Way Supervisor** (`ACCEPT` / `REFINE` / `ESCALATE`) | **Partially explored / Potentially novel in edge diffusion** | High | Moves beyond binary review or always-refine to budget-aware selective refinement + human escalation. |
| **Multi-Signal Regional Difficulty Score** $D(x) = w_1 H + w_2 U_{\text{epi}} + w_3 B$ | **Incremental unless calibrated & ablated** | Medium | Must prove non-redundancy & error correlation via held-out patient-level CV (never claim entropy alone is novel!). |
| **Pre-Inference Structural & Phase QA Gate** | **Incremental / Strong Systems Contribution** | High | Stops invalid/unenhanced MRI scans at `0 MB` GPU VRAM before diffusion runs. |
| **Independent `nnU-Net v2` Benchmark on MAMA-MIA** | **Established baseline** | High | Fills a major gap in `AGENT-DIFF-X` (which cited nnU-Net `[32]` but omitted it from Table VII!). |

---

## 3. nnU-Net Role Decision (`NNUNET_ROLE_ANALYSIS.md`)

- **Option A — Independent Benchmark Baseline (SELECTED):** Strongest scientifically. Evaluates `nnU-Net v2` separately on the exact same MAMA-MIA 306-case `test_split` (fixing `AGENT-DIFF-X`'s omission of `nnU-Net` from Table VII). Keeps `AGENT-DIFF-X` replication 100% pure.
- **Option B — Conditioning Source for Diffusion:** Rejected for initial replication (contaminates faithful reproduction; can be explored later as a `HiDiff`-style extension).
- **Option C — Disagreement Uncertainty Reference:** Optional future ablation (adds a second model at inference, hurting edge VRAM/latency).
- **Option D — Preprocessing Reference:** Useful sanity check (`1 mm³` spacing, Z-score), while still documenting paper Table VI preprocessing separately.
