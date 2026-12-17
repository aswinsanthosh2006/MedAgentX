# MedAgent-X — Revised Implementation Plan & Execution Roadmap

> **Target Workspace:** `E:\Medagentx`  
> **Target Completion Date:** Monday, 12 October 2026  
> **Target Device:** Edge Workstation (NVIDIA GeForce RTX 3050 Laptop GPU, 6GB VRAM, Windows 11)  
> **Status:** AUDITED & REVISED (User Feedback Incorporated) — Ready for Execution  

---

## 1. Project Objective & Scope

MedAgent-X is an **inference-first, resource-aware multi-agent software framework** for 3D breast tumor segmentation on DCE-MRI volumes using consumer edge hardware.

The system integrates:
1. **Quality Assessment (`QualityChecker`)**: Pre-inference validation of input spatial geometry, missing data, and intensity sanity.
2. **Adaptive Preprocessing (`Preprocessor`)**: Target spacing (`1.0 × 1.0 × 1.0` mm isotropic) and Z-score normalization matching pretrained model expectations.
3. **Model Inference (`NnUnetSegmenter`)**: Pretrained 3D UNet (`Dataset105_full_image`, MAMA-MIA dataset weights) evaluated on RTX 3050 with VRAM monitoring and fallback strategies.
4. **Tri-Planar Visualization (`SliceOverlayVisualizer`)**: Axial, coronal, and sagittal multi-contrast tumor contour overlays.
5. **Evaluation Engine (`MetricsCalculator`)**: 3D Dice, IoU, Precision, Recall, and lesion volume ($cm^3$) computation with spatial alignment checks.
6. **Edge Resource Monitoring (`HardwareMonitor`)**: Peak GPU VRAM utilization (`torch.cuda.max_memory_allocated`), CPU %, RAM %, and inference latency measurement.
7. **AI-Assisted Technical Reporting (`ReportGenerator`)**: Clinical/technical report synthesis in Markdown/JSON.

---

## 2. Resource Inventory & Audit Findings

| Component | Current Workspace State | Audit Verification Note |
| :--- | :--- | :--- |
| **Workspace Path** | `E:\Medagentx` | Confirmed canonical path. |
| **Python Runtime** | `Python 3.11.9` (`.venv`) | **OPERATIONAL.** Environment `.venv` verified functional. `torch 2.12.1+cu132` and `torchvision 0.27.1+cu132` installed. |
| **Synthetic Test Data** | `data/raw/synthetic_mri.nii.gz` & `synthetic_gt.nii.gz` | **VERIFIED.** Shape `(128, 128, 64)`, 4,029 lesion voxels present. |
| **Pretrained Model** | `models/nnunet/full_image_dce_mri_tumor_segmentation` | **VERIFIED.** Folds 0–4 `checkpoint_final.pth` (251 MB each), `dataset.json`, and `plans.json` present. |
| **MAMA-MIA Dataset** | `data/raw/MAMA-MIA` | **IN PROGRESS.** 1,402 files (16.30 GB) downloaded via Synapse background worker. Candidate case `DUKE_019` identified for first inference pass. |
| **Source Modules** | `src/` | Currently contains `.gitkeep`. Core agents to be created in priority order. |
| **Scripts & Utility** | `scripts/` | `download_mama_mia.py`, `inspect_mama_mia.py`, `find_test_cases.py`, `inspect_one_case.py`. |

---

## 3. Technical Corrections & Core Guidelines

1. **Target Spacing Standard:** Target spacing is **`1.0 × 1.0 × 1.0` mm isotropic** matching `plans.json`.
2. **Inference-First Prioritization:** Real-case single-case inference (`DUKE_019`) is prioritized over batch orchestration.
3. **Environment Verification:** `.venv` is confirmed functional; no rebuild needed.
4. **VRAM Validation & Fallbacks:** Empirical VRAM tracking (`torch.cuda.max_memory_allocated()`). If 3D fullres exceeds 6 GB VRAM, apply step size tuning (`step_size=0.75`), batch size 1, or CPU fallback.
5. **DCE Phase Confirmation:** Verify exact DCE-MRI phase (pre-contrast vs post-contrast) expected by `Dataset105_full_image` model channel 0 (`T1`) before loading test case files.
6. **Spatial Mask Alignment Check:** Before calculating Dice/IoU, programmatically verify patient ID, image shape, voxel spacing, origin, and affine transformation matrix alignment between MRI volume and ground-truth mask.

---

## 4. Directory Structure Layout

```
E:\Medagentx\
├── .venv/                      # Python 3.11 Virtual Environment (Verified Operational)
├── data/
│   ├── raw/                    # Synthetic NIfTI & MAMA-MIA MRI volumes
│   ├── processed/              # Verified preprocessed volumes
│   └── predictions/            # Generated 3D NIfTI segmentation masks
├── models/
│   └── nnunet/
│       └── full_image_dce_mri_tumor_segmentation/ # Checkpoints (Folds 0-4), dataset.json, plans.json
├── src/                        # Core MedAgent-X Package
│   ├── __init__.py
│   ├── io/                     # NIfTI loader/writer & spatial metadata
│   │   ├── __init__.py
│   │   └── nifti_handler.py
│   ├── preprocessing/          # Data QA & spatial normalization
│   │   ├── __init__.py
│   │   ├── quality_checker.py
│   │   └── normalizer.py
│   ├── models/                 # Model wrappers
│   │   ├── __init__.py
│   │   └── nnunet_wrapper.py
│   ├── coordinator/            # Transparent rule-based coordinator
│   │   ├── __init__.py
│   │   └── rule_coordinator.py
│   ├── uncertainty/            # Boundary heuristics & probability entropy
│   │   ├── __init__.py
│   │   └── uncertainty_map.py
│   ├── explainability/         # Multi-planar visual overlays
│   │   ├── __init__.py
│   │   └── slice_overlay.py
│   ├── evaluation/             # Metrics calculator (Dice, IoU, Volume)
│   │   ├── __init__.py
│   │   └── metrics_calculator.py
│   ├── monitoring/             # VRAM, RAM, CPU telemetry
│   │   ├── __init__.py
│   │   └── hardware_monitor.py
│   └── reporting/              # Structured clinical/technical report builder
│       ├── __init__.py
│       └── report_generator.py
├── tests/                      # Verification unit tests
│   ├── create_synthetic_mri.py
│   ├── test_quality_checker.py
│   ├── test_metrics.py
│   └── test_coordinator.py
├── outputs/
│   ├── figures/                # Tri-planar overlays & plots
│   ├── metrics/                # Evaluation JSON outputs
│   ├── logs/                   # System execution logs & implementation_status.md
│   └── reports/                # AI-assisted technical reports (.md/.json)
├── docs/                       # Architecture docs & technical decisions
│   ├── TECHNICAL_DECISIONS.md
│   └── REVISED_IMPLEMENTATION_PLAN.md
├── scripts/                    # Helper utility scripts
├── run_pipeline.py             # CLI entrypoint
├── requirements_phase1.txt     # Core requirements
└── README.md                   # Setup & execution guide
```

---

## 5. Priority Roadmap

### Priority 0 — Environment & Phase Confirmation
- **Tasks:**
  - Verify `torch.cuda.is_available()` and GPU visibility on RTX 3050 in `.venv`.
  - Confirm `Dataset105_full_image` model channel 0 (`T1`) DCE-MRI phase convention (pre-contrast vs post-contrast).
- **Deliverables:** Verified GPU execution environment and DCE-MRI input specification.

### Priority 1 — First Valid Real-Case Inference (Core Milestone)
- **Tasks:**
  - Locate completed MAMA-MIA test case `DUKE_019` matching the verified DCE-MRI phase.
  - Implement `src/models/nnunet_wrapper.py` wrapping official `nnunetv2` inference.
  - Run inference pass on GPU while logging peak VRAM with `torch.cuda.max_memory_allocated()`.
  - Apply VRAM memory fallbacks if GPU memory limits are reached.
  - Save predicted 3D segmentation mask to `data/predictions/DUKE_019_pred.nii.gz`.
- **Deliverables:** First saved 3D NIfTI segmentation predicted from a clinical MRI volume.

### Priority 2 — Spatial Mask Alignment & Visualization
- **Tasks:**
  - Verify spatial header alignment (shape, spacing, affine) between `DUKE_019` image and expert mask.
  - Implement `src/visualization/slice_overlay.py` for axial, coronal, and sagittal tri-planar contour overlays.
  - Implement `src/evaluation/metrics_calculator.py` computing 3D Dice, IoU, Precision, Recall, and Volume ($cm^3$).
  - Validate evaluation metrics with synthetic unit tests in `tests/test_metrics.py`.
- **Deliverables:** PNG tri-planar overlays in `outputs/figures/` and metric JSON in `outputs/metrics/`.

### Priority 3 — Core Pipeline Agents (`src/`)
- **Tasks:**
  - Implement `QualityChecker`: check affine validity, zero volume, NaNs, intensity bounds.
  - Implement `Preprocessor`: check spatial resolution, orientation, and delegate model normalization.
  - Implement `HardwareMonitor`: log peak GPU VRAM, CPU %, RAM %, and runtime seconds.
  - Implement `ReportGenerator`: generate structured Markdown technical summary.
- **Deliverables:** Modular agent implementations in `src/`.

### Priority 4 — Adaptive Rule Coordinator & CLI Pipeline (`run_pipeline.py`)
- **Tasks:**
  - Implement `src/coordinator/rule_coordinator.py` linking QA -> Preprocess -> Segment -> Evaluate -> Visualize -> Monitor -> Report.
  - Create `run_pipeline.py` supporting `--input`, `--output`, `--ground-truth`, `--mode synthetic|single-case`.
- **Deliverables:** One-command execution interface.

### Priority 5 — Optional Extensions & Refinements
- **Tasks:**
  - Model uncertainty entropy map (`src/uncertainty/`).
  - Multi-fold model ensemble inference (Folds 0–4 average).
  - Multi-case batch execution script.

### Priority 6 — Final System Verification & Documentation
- **Tasks:**
  - Execute integration test pass on synthetic and real case `DUKE_019`.
  - Update `outputs/logs/implementation_status.md` to `VERIFIED`.
  - Finalize `README.md` with reproducible commands and performance figures.

---

## 6. Monday Completion Criteria (12 October 2026)

### Minimum Viable Demonstration (Must Have)
- [x] Environment audit completed and documented.
- [x] Python 3.11 environment verified operational with PyTorch CUDA (`torch 2.12.1+cu132`).
- [ ] 1 real MAMA-MIA DCE-MRI case (`DUKE_019`) successfully passes through pretrained nnU-Net.
- [ ] Predicted 3D segmentation mask saved in NIfTI format.
- [ ] Tri-planar slice overlay PNG figure generated in `outputs/figures/`.
- [ ] Empirical runtime and peak GPU VRAM logged.
- [ ] Structured AI-assisted technical report generated in `outputs/reports/`.

### Strong Demonstration (Target)
- [ ] All Minimum Viable criteria met.
- [ ] Expert ground-truth mask evaluated with Dice, IoU, Precision, Recall, and Volume ($cm^3$) after spatial alignment check.
- [ ] Unit tests for QA and evaluation metrics passing clean.
- [ ] One-command CLI pipeline (`run_pipeline.py --mode single-case --input ...`) executing end-to-end.

### Stretch Goals (Optional)
- [ ] Probability-based uncertainty entropy map generation.
- [ ] Multi-fold ensemble prediction across Folds 0–4.
- [ ] Batch benchmark run across 5 MAMA-MIA test cases.
