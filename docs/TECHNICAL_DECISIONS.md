# MedAgent-X — Technical Decisions & Architecture Rationale

> **Workspace Path:** `E:\Medagentx`  
> **Last Audit Date:** 10 October 2026  
> **Target Completion Date:** Monday, 12 October 2026  

---

## 1. Canonical Project Location
- **Decision:** The project path is strictly fixed to `E:\Medagentx`.
- **Rationale:** Prevents path fragmentation, broken relative imports, or duplicate workspace trees (e.g., `E:\MedAgent-X`).

---

## 2. Python Environment & Execution Policy
- **Decision:** Target Python runtime is Python 3.11.9 (`.venv`).
- **Environment Verification Update:** `.\.venv\Scripts\python.exe` is functional and operational. `torch 2.12.1+cu132` and `torchvision 0.27.1+cu132` have been verified as successfully installed inside `.venv`.
- **Policy:** Do NOT recreate or rebuild the virtual environment. Verify execution directly in `.venv`.

---

## 3. Pretrained nnU-Net Model Integration Strategy
- **Decision:** Use official `nnunetv2` inference wrappers (`nnUNetPredictor` or official CLI) loading pretrained model weights from `models/nnunet/full_image_dce_mri_tumor_segmentation`.
- **Model Specifications Verified from `dataset.json` & `plans.json`:**
  - **Dataset Name:** `Dataset105_full_image`
  - **Input Modality / Channel 0:** `T1` primary DCE-MRI contrast phase.
  - **Labels:** Background (`0`), Tumor (`1`).
  - **Target Isotropic Spacing:** `[1.0, 1.0, 1.0]` mm isotropic (`plans.json`).
  - **Normalization:** `ZScoreNormalization`.
  - **Available Configurations:** `3d_fullres` (patch size `128×128×128`, batch size 2, 6 UNet stages) and `2d`.
  - **Checkpoints:** Folds 0–4 present at `models/nnunet/full_image_dce_mri_tumor_segmentation/fold_X/checkpoint_final.pth` (~251 MB per fold).

---

## 4. DCE-MRI Phase & Input Channel Verification
- **Decision:** Confirm exact DCE-MRI contrast phase required by `Dataset105_full_image` prior to inference.
- **Protocol:**
  - Inspect MAMA-MIA dataset documentation and repository specs.
  - Verify whether channel 0 corresponds to pre-contrast T1, first post-contrast T1, or subtraction volume.
  - Match candidate test case files (`DUKE_019`, `DUKE_021`, etc.) against this exact modality convention.

---

## 5. Single-Case-First Milestone Execution
- **Decision:** Implementation follows an **Inference-First Roadmap**.
- **First Clinical Case:** `DUKE_019` from `data/raw/MAMA-MIA`.
- **Rationale:** Demonstrating end-to-end inference, visualization, resource tracking, and report generation on one real DCE-MRI case by Monday is far more valuable than implementing unused abstractions across missing dataset splits.

---

## 6. GPU VRAM Strategy & Memory Fallbacks (RTX 3050 6GB)
- **Decision:** Do NOT assume 3D sliding-window inference and FP16 will fit in 6 GB VRAM without empirical validation.
- **Validation Protocol:**
  - Run initial single-case inference on RTX 3050 with `torch.cuda.max_memory_allocated()` active.
  - If GPU VRAM is exceeded (OOM error):
    1. Adjust sliding-window step size (`step_size=0.75`).
    2. Force batch size 1.
    3. Fall back to 2D configuration or CPU inference if GPU VRAM cannot accommodate full volume windowing.

---

## 7. Spatial Compatibility & Mask Alignment Standard
- **Decision:** Ground-truth expert mask evaluation requires mandatory spatial header verification prior to metric calculation.
- **Checklist:**
  1. Patient ID & cohort identifier match (`DUKE_019`).
  2. Matrix dimension match ($X \times Y \times Z$).
  3. Voxel spacing ($dx, dy, dz$) match.
  4. Affine transformation matrix & physical origin orientation alignment.
- **Rule:** Never compute Dice or IoU metrics if physical space alignment or affine matrices differ between prediction and expert mask.

---

## 8. Evaluation & Metric Calculation Standard
- **Metrics:** 3D Dice Similarity Coefficient (DSC), Intersection over Union (IoU), Precision, Recall, and Tumor Volume ($cm^3$).
- **Zero Denominator Handling:**
  - Both masks empty ($GT=0, Pred=0$): $Dice = 1.0, IoU = 1.0$.
  - Disjoint or one mask empty ($GT>0, Pred=0$ or vice-versa): $Dice = 0.0, IoU = 0.0$.

---

## 9. Explainability & Uncertainty Boundaries
- **Terminology:**
  - **Slice Overlays:** Multi-planar (axial, coronal, sagittal) high-contrast contour overlays on original DCE-MRI. (Visualization component).
  - **Boundary Heuristic:** Morphological gradient or boundary distance map highlighting outer voxel shell.
  - **Uncertainty Estimation:** Softmax probability entropy across predicted lesion margins.
- **Rule:** Never mislabel a morphological boundary heuristic as calibrated Bayesian uncertainty.

---

## 10. Hardware Resource Telemetry Policy
- **Metrics Collected:** Wall-clock time (sec), Peak VRAM (`torch.cuda.max_memory_allocated`), CPU %, System RAM %.
- **Constraint:** Hardware monitor collects empirical runtime metrics without blocking main inference loops. All non-measurable fields are logged as `N/A`.

---

## 11. Clinical Safety & Framing
- **Positioning:** MedAgent-X is an **AI-assisted technical report generator and research prototype**.
- **Disclaimer:** The system does not provide automated medical diagnoses or treatment recommendations. All generated reports explicitly state data source and model confidence boundaries.
