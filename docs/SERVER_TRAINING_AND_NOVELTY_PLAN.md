# MedAgent-X — Server-GPU Training, Maximum-Dice & Publishability Plan

> **Purpose:** Separate server-GPU training and research-grade evaluation plan designed to maximize 3D breast tumor segmentation Dice irrespective of GPU limits, outperform `AGENT-DIFF-X` on a leak-free held-out benchmark, and preserve MedAgent-X's consumer-edge deployment novelty.  
> **Dataset:** MAMA-MIA (`data/raw/MAMA-MIA/train_test_splits.csv`)  
> **Verified Split Coverage:** `1,198 / 1,200` `train_split` cases and **`306 / 306` (`100%`)** `test_split` cases have all three core DCE-MRI channels (`_0000`, `_0001`, `_0002`) + expert ground-truth masks.

---

## 1. Non-Negotiable Anti-Leakage Rule (For IEEE Publishability)

- **Do NOT fine-tune `Dataset105_full_image` on MAMA-MIA** for final test claims: `Dataset105_full_image` was trained on `6,941` cases without stored case IDs, so MAMA-MIA `test_split` overlap is strongly suspected. Fine-tuning it invalidates unseen-test claims.
- **Train strictly from scratch (or from a non-MAMA-MIA-overlapping initialization) on `train_split` (`1,198` cases)**, tune all hyperparameters/thresholds via **5-fold cross-validation inside `train_split`**, and evaluate **once** on the held-out **`test_split` (`306` cases)** across `DUKE`, `ISPY1`, `ISPY2`, and `NACT`.

---

## 2. Strategies to Maximize Dice Score (Irrespective of Training GPU)

### 2.1 Multi-Channel Kinetic DCE-MRI Input (Highest Accuracy Lever)
Current single-channel (`_0002`) inference cannot distinguish tumor enhancement from hyperintense background parenchymal enhancement (BPE), causing false-positive drops (e.g., `NACT_03`: `Precision=0.0642`, `ISPY2_102212`: `Precision=0.3534`).

Configure a **4-channel nnU-Net v2 input** (losing `0` test cases since all 306 `test_split` scans contain `_0000`–`_0002`):
- **Channel 0 (`_0000`):** Pre-contrast T1 baseline (anatomy + native T1 hyperintensity).
- **Channel 1 (`_0001`):** Early post-contrast wash-in phase.
- **Channel 2 (`_0002`):** Peak post-contrast arterial phase.
- **Channel 3 (`sub_02_00`):** Derived wash-in subtraction volume (`_0002 - _0000`, clipped `>= 0` or raw signed) to isolate true vascular contrast uptake.

### 2.2 High-Capacity 3D Backbones (`nnUNetv2` Residual Encoder + Baselines)
Train and benchmark the following on the exact same `train_split` → `test_split` partition on a **24–80 GB Server GPU** (e.g., RTX 4090 / A100 / H100):
1. **Primary Candidate — `nnUNetResEncUNetLPlans` (or `MPlans`) `3d_fullres`:**
   - Residual Encoder 3D U-Net (`nnunetv2` official `ResEncUNet` planner), which consistently outperforms standard `PlainConvUNet` on 3D oncology segmentation.
   - Use larger server patch sizes (e.g., `160×160×160` or `192×192×128` via `ResEncUNetL`) during training, while verifying inference compatibility on 4–6 GB edge GPUs (or training a paired `ResEncUNetM` edge-friendly student if `L` exceeds 6 GB VRAM).
2. **Required Comparative Baselines (Same 306-Case `test_split`):**
   - **Standard 3D `PlainConvUNet` (`nnUNetPlans` `3d_fullres`)** — single-channel `_0002` vs. 4-channel kinetic ablation.
   - **3D Transformer / Hybrid Baseline** (e.g., `SwinUNETR` or `MedNeXt` via MONAI/nnU-Net) to directly compare against `AGENT-DIFF-X`'s reported baseline family (`UNet`, `TransUNet`, `SwinUNETR`).
   - **Existing `Dataset105_full_image` checkpoint** (reported separately with explicit suspected-overlap disclosure).

### 2.3 Training & Loss Optimizations for Small & Heterogeneous Tumors
- **Loss Function:** Compound **Dice + Cross-Entropy + Focal / Tversky loss** (or `nnUNetTrainerDiceTopK10` / `Focal` variant) to prevent gradient dominance by large tumors (`35–50 cm³`) over `<1 cm³` lesions (like `NACT_03`, `0.84 cm³`).
- **Sampling & Augmentation:** Increase foreground oversampling (`oversample_foreground_percent` / lesion-centered patches), intensity gamma/bias-field/Rician-noise augmentations to improve robustness across `DUKE`, `ISPY1`, `ISPY2`, and `NACT` scanner physics.
- **Extended Training Schedule:** Full `1000`–`2000` epochs with cosine/poly LR and EMA checkpointing across **all 5 folds** on `train_split`.

### 2.4 Inference & Postprocessing Optimizations (Zero Leakage)
Tune exclusively on `train_split` 5-fold out-of-fold (OOF) validation predictions:
- **5-Fold Ensemble + Dense Overlap (`tile_step_size=0.5`) + TTA** (server / high-VRAM mode) vs. **Selective 5-Fold Escalation** (edge mode: `fold=0, step=0.5` by default; escalate to 5-fold + TTA when entropy exceeds borderline threshold).
- **CV-Tuned Probability Threshold & Connected-Component Pruning:** Sweep foreground threshold ($p \in [0.40, 0.75]$) and minimum island volume ($\text{cm}^3$) on `train_split` OOF probabilities to eliminate scattered false-positive islands.

---

## 3. Requirements to Make MedAgent-X Novel & Publish-Worthy

Higher Dice alone is not enough for an IEEE journal/conference paper; **MedAgent-X must win on both accuracy AND trustworthy edge systems engineering** compared to `AGENT-DIFF-X`:

### 3.1 Four Distinct Novelty Pillars (vs. `AGENT-DIFF-X`)
1. **Zero-Waste Pre-Inference Quality & Phase Gate:**
   - Structural QA (`QualityChecker`) + automated DCE phase/contrast-uptake sanity check (`_0002` vs `_0000` enhancement check) that rejects corrupted or unenhanced scans in `<1 s` at **`0 MB` GPU VRAM**, preventing silent `Dice=0.07` failures.
2. **Hardware-Adaptive Multi-GPU Execution & Safe OOM Recovery:**
   - Unlike `AGENT-DIFF-X` (which relies on an RL controller tuning diffusion steps for one model family), MedAgent-X provides `HardwareProfiler` + `ResourceAwareStrategySelector` + verified CUDA OOM recovery (`perform_everything_on_device=False` → single-fold → fresh `nnUNetPredictor` CPU fallback) across heterogeneous GPUs (4 GB, 6 GB, 12+ GB, server GPU, CPU).
3. **Calibrated Selective Segmentation & Escalation Triage:**
   - Patient-level CV calibrated Shannon entropy routing (tumor-ROI `high_entropy_fraction` + `mean_entropy_in_tumor`), supporting:
     - **Selective Escalation:** Fast single-fold inference on confident scans; automatic 5-fold + TTA escalation on borderline scans.
     - **Human-in-the-Loop Routing:** Reporting **Unfiltered Test Dice** AND **Selective (Auto-Accepted) Dice + Coverage %** alongside **Risk-Coverage curves**.
4. **Two-Stage Server-to-Edge Deployment Proof:**
   - Proving that a **multi-channel `ResEncUNet` trained on a server GPU** deploys cleanly on a **6 GB consumer laptop GPU** (`<2.5 GB` peak VRAM) with zero loss in calibrated reliability.

### 3.2 Mandatory Metrics & Statistical Rigor for Publication
Every table comparing models on the 306-case `test_split` must include:
- **Segmentation Quality:** 3D **Dice (DSC)**, **IoU**, **95% Hausdorff Distance (`HD95`, mm)**, **Precision**, **Recall / Sensitivity**, **Specificity**, and **Absolute Volume Error** ($|\Delta V|\ \text{cm}^3$).
- **Uncertainty & Calibration:** **Expected Calibration Error (`ECE`)**, **Brier Score**, **Failure-Detection ROC-AUC / PR-AUC** (`Dice < 0.70`), and **Risk-Coverage AUC**.
- **Edge Systems Telemetry:** **Peak Allocated VRAM (MB)**, **Peak Reserved VRAM (MB)**, **Latency (s/volume)**, **OOM / Fallback Count** across tested GPUs.
- **Statistical Significance:** Per-cohort breakdown (`DUKE`, `ISPY1`, `ISPY2`, `NACT`), **95% bootstrap confidence intervals**, and **paired Wilcoxon signed-rank tests ($p < 0.05$)** against baselines.

---

## 4. Phased Server-GPU Execution Plan (`S1`–`S6`)

| Phase | Name | Concrete Actions | Target Hardware | Exit Criteria |
| :---: | :--- | :--- | :--- | :--- |
| **S1** | **Dataset Conversion & Split Verification** | Write converter building `nnUNet_raw/Dataset201_MAMAMIA_4ch` from `train_test_splits.csv` (`1,198` train / `306` test) with channels `[0000, 0001, 0002, sub_02_00]` and verify affine/shape match across all phases. | CPU (Local or Server) | `nnUNetv2_plan_and_preprocess -d 201 -pl nnUNetPlannerResEncL` passes with 0 errors. |
| **S2** | **Add `HD95` & `ECE` to `MetricsCalculator`** | Extend `src/evaluation/metrics_calculator.py` with `HD95` (mm, using `scipy.ndimage` / `SimpleITK` surface distance) and voxel/case `ECE`. | Local (CPU) | Unit-tested in `tests/test_core.py`. |
| **S3** | **Train Multi-Phase `ResEncUNet` & Baselines** | Train 5 folds (`0–4`) of `ResEncUNet` (and `PlainConvUNet` 1-ch vs 4-ch + `SwinUNETR` baseline) strictly on `train_split` (`1,198` cases). | Server GPU (24–80 GB) | All 5 fold `checkpoint_final.pth` + OOF validation `.npz` predictions saved. |
| **S4** | **OOF Postprocessing & Entropy Calibration** | Using `train_split` 5-fold OOF predictions only: tune probability threshold, min island size, and ROC/Youden's $J$ entropy threshold $\tau^*$ + selective-escalation band. | Server or Local | Locked config JSON derived 100% from `train_split` OOF (zero `test_split` leakage). |
| **S5** | **Held-Out 306-Case `test_split` Evaluation** | Run locked pipeline on `test_split` (`306` cases) on both **Server GPU** (speed upper bound) and **RTX 3050 6 GB + other GPUs** (edge verification). | Server GPU + Edge GPUs | Full 306-case JSON/CSV results with Dice, HD95, ECE, VRAM, latency, and Wilcoxon $p$-values. |
| **S6** | **Edge Packaging & Paper Artifacts** | Integrate winning server-trained weights into MedAgent-X `models/`, update `docs/HARDWARE_COMPATIBILITY.md`, and generate publication tables/plots (Risk-Coverage, Cohort Boxplots, 3D renders). | Local | Reproducible MedAgent-X release + IEEE-ready tables and figures. |

---

## 5. Practical Server Hardware Recommendations
- **Minimum Server GPU:** 1× **24 GB VRAM** (RTX 3090 / 4090 / L4 / A5000) — sufficient for `nnUNetResEncUNetM/L` `3d_fullres` (expect ~18–36 hrs per fold for 1,198 3D cases, or ~2–3 days for 5 folds).
- **Ideal Server GPU:** 1× **40–80 GB VRAM** (A100 / H100) or multi-GPU DDP (`-num_gpus 2..4`) — trains all 5 folds in parallel in ~12–24 hrs and supports larger patch sizes (`192×192×128`) and baseline transformer comparisons (`SwinUNETR` / `MedNeXt`).
- **Storage Needed:** ~150–250 GB fast NVMe SSD for `nnUNet_raw` + `nnUNet_preprocessed` + 5-fold checkpoints/OOF `.npz` files.
