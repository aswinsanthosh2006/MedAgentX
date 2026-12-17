# MedAgent-X: Multi-Agent Adaptive AI Framework for Explainable 3D Breast Tumor Segmentation

> **Target Workspace:** `E:\MedAgent-X`  
> **Target Completion Date:** Monday, 12 October 2026  
> **Hardware Profile:** Consumer Edge Device (NVIDIA GeForce RTX 3050 Laptop GPU, 6GB VRAM, Windows 11, >800GB SSD)

---

## 1. Directory & File Architecture Layout

```
E:\MedAgent-X\
├── .venv/                      # Python Virtual Environment
├── data/
│   ├── raw/                    # Raw MRI volumes (Synthetic NIfTI & MAMA-MIA dataset)
│   ├── processed/              # Normalized, resampled 3D arrays & target masks
│   └── nnunet_raw/             # Preformatted dataset structure for nnU-Net inference
├── configs/
│   ├── default_config.json     # Pipeline & coordinator rule definitions
│   └── preprocessing.json      # Quality thresholds & normalization parameters
├── src/                        # Core MedAgent-X Package
│   ├── __init__.py
│   ├── io/                     # NIfTI loader/writer & spatial metadata handlers
│   │   ├── __init__.py
│   │   └── nifti_handler.py
│   ├── preprocessing/          # Data pipeline & quality assessment
│   │   ├── __init__.py
│   │   ├── quality_checker.py  # Quality Assessment Agent (PASS/WARN/FAIL)
│   │   ├── normalizer.py       # Z-Score & Min-Max intensity normalization
│   │   └── resampler.py        # Spatially-aware isotropic resampling
│   ├── models/                 # Segmentation models & wrappers
│   │   ├── __init__.py
│   │   ├── base_segmenter.py   # Abstract segmenter interface
│   │   └── nnunet_wrapper.py   # nnU-Net v2 / MAMA-MIA model wrapper
│   ├── coordinator/            # Multi-Agent Orchestration Engine
│   │   ├── __init__.py
│   │   └── rule_coordinator.py # Rule-based adaptive coordinator (7 Agents)
│   ├── uncertainty/            # Confidence & boundary uncertainty
│   │   ├── __init__.py
│   │   └── uncertainty_map.py  # Boundary heuristic & probability maps
│   ├── explainability/         # Interpretability & overlays
│   │   ├── __init__.py
│   │   └── slice_overlay.py    # Multi-planar mask overlay visualizer
│   ├── evaluation/             # Metrics calculation engine
│   │   ├── __init__.py
│   │   └── metrics_calculator.py # 3D Dice, IoU, Precision, Recall
│   ├── visualization/          # Plotting & 3D figure export
│   │   ├── __init__.py
│   │   └── slice_viewer.py     # Axial, Coronal, Sagittal tri-planar plots
│   ├── monitoring/             # System resource tracking
│   │   ├── __init__.py
│   │   └── hardware_monitor.py # GPU VRAM, RAM, CPU utilization logger
│   └── reporting/              # Clinical report generation
│       ├── __init__.py
│       └── report_generator.py # Technical/Clinical AI report builder
├── tests/                      # Verification test suite
│   ├── create_synthetic_mri.py # 3D Breast MRI synthetic generator
│   ├── test_quality_checker.py # Data quality unit tests
│   ├── test_preprocessing.py   # Normalization & resampling tests
│   ├── test_metrics.py         # Dice & IoU edge-case unit tests
│   └── test_coordinator.py     # End-to-end coordinator flow test
├── outputs/
│   ├── figures/                # Validation plots, overlays, & tri-planar views
│   ├── metrics/                # Evaluation JSON logs & benchmark results
│   ├── logs/                   # System execution logs & implementation_status.md
│   └── reports/                # Generated clinical/technical markdown reports
├── run_pipeline.py             # Main CLI Entry Point
├── requirements_phase1.txt     # Core dependencies
├── .gitignore                  # Git tracking exclusion rules
└── README.md                   # Project documentation & execution guide
```

---

## 2. Multi-Agent System Design

MedAgent-X utilizes a **transparent, rule-based adaptive coordinator** orchestrating 7 specialized software agents:

1. **Quality Assessment Agent (`QualityChecker`)**: Inspects uncompressed NIfTI files for NaNs, extreme intensity outliers, invalid dimensions, missing affine metadata, or empty volumes. Emits `PASS`, `WARNING`, or `ERROR`.
2. **Adaptive Preprocessing Agent (`Preprocessor`)**: Configures Z-score intensity normalization and spatial resampling based on the model target spatial resolution ($1.0 \text{ mm} \times 1.0 \text{ mm} \times 1.5 \text{ mm}$).
3. **Segmentation Agent (`NnUnetSegmenter`)**: Wraps pretrained MAMA-MIA nnU-Net model weights for inference on 6GB VRAM edge devices.
4. **Uncertainty Estimation Agent (`UncertaintyEstimator`)**: Computes boundary confidence maps or softmax entropy across predicted lesion margins.
5. **Explainability Agent (`SliceOverlayVisualizer`)**: Renders tri-planar multi-contrast overlays (axial, coronal, sagittal) highlighting tumor boundaries.
6. **Hardware Monitoring Agent (`HardwareMonitor`)**: Measures peak GPU VRAM usage (`torch.cuda.max_memory_allocated`), CPU %, system RAM %, and inference wall-clock time.
7. **AI-Assisted Clinical Report Generator (`ReportGenerator`)**: Compiles structured Markdown/JSON reports summarizing case ID, quality flags, lesion volume ($cm^3$), Dice score (if ground truth available), and hardware efficiency metrics.

---

## 3. Stage-by-Stage Implementation Plan

### Stage 0: Audit & Workspace Environment Setup
- **Tasks:**
  - Verify Python environment (`C:\Users\aswin\AppData\Local\Programs\Python\Python313` / Python 3.13) and `.venv` setup on `E:\MedAgent-X`.
  - Verify PyTorch + CUDA 13.2 / 12.x compatibility for RTX 3050 Laptop GPU.
  - Generate `outputs/logs/implementation_status.md` tracking all modules.

### Stage 1: Synthetic Pipeline Completion & Unit Testing
- **Tasks:**
  - Run synthetic 3D generator to create `data/raw/synthetic_mri.nii.gz` and `synthetic_gt.nii.gz`.
  - Validate shapes, affines, voxel counts, and intensity bounds.
  - Implement tri-planar visualization script for synthetic validation.
  - Implement Dice & IoU unit tests covering:
    - Identical masks (Dice = 1.0).
    - Non-overlapping masks (Dice = 0.0).
    - Partial overlap cases (e.g. 50% boundary offset).

### Stage 2: Data Preprocessing & Quality Assessment Engine
- **Tasks:**
  - Implement `src/io/nifti_handler.py` for standard loading/saving preserving spatial orientation.
  - Implement `src/preprocessing/quality_checker.py` detecting NaNs, zero volumes, and voxel dimension mismatch.
  - Implement `src/preprocessing/normalizer.py` supporting Z-score normalization and truncation of extreme MRI intensity tails (0.5th to 99.5th percentiles).
  - Implement `src/preprocessing/resampler.py` using SimpleITK for continuous intensity resampling and nearest-neighbor label resampling.

### Stage 3: Real MRI Dataset Integration (MAMA-MIA)
- **Tasks:**
  - Audit MAMA-MIA dataset download structure on `E:\MedAgent-X\data\raw\MAMA-MIA`.
  - Map DCE-MRI phases (pre-contrast, post-contrast) and ground-truth NIfTI segmentations.
  - Create dataset converter script to structure cases into nnU-Net format (`Dataset001_MAMAMIA`).
  - Document access requirements and licensing.

### Stage 4: Pretrained nnU-Net Model Integration
- **Tasks:**
  - Set up `nnunetv2` wrapper in `src/models/nnunet_wrapper.py`.
  - Download official MAMA-MIA model weights or configure compatible 3D UNet model.
  - Create temporary staging directories for single-case edge inference.
  - Ensure memory optimization for 6GB VRAM limits (batch size 1, FP16 mixed precision).

### Stage 5: Evaluation & Tri-Planar Visualization Engine
- **Tasks:**
  - Implement `src/evaluation/metrics_calculator.py` calculating:
    $$\text{Dice} = \frac{2 |X \cap Y|}{|X| + |Y|}, \quad \text{IoU} = \frac{|X \cap Y|}{|X \cup Y|}$$
  - Handle empty masks gracefully without division by zero.
  - Export PNG tri-planar figures (axial, coronal, sagittal) with colored segmentation overlays into `outputs/figures/`.

### Stage 6: Multi-Agent Adaptive Coordinator Implementation
- **Tasks:**
  - Implement `src/coordinator/rule_coordinator.py`.
  - Connect all 7 agent modules into a cohesive pipeline flow.
  - Support execution modes: `--synthetic-test`, `--single-case`, `--batch-dataset`.
  - Enforce rule-based branching (e.g., skip inference if QA fails).

### Stage 7: Uncertainty & Explainability Modules
- **Tasks:**
  - Implement `src/uncertainty/uncertainty_map.py`: boundary distance transform and entropy map generation.
  - Implement `src/explainability/slice_overlay.py`: high-contrast contour outlines overlaid on original T1/DCE MRI scans.

### Stage 8: Edge Hardware Monitoring & Clinical Report Generation
- **Tasks:**
  - Implement `src/monitoring/hardware_monitor.py` tracking VRAM, RAM, CPU %, and inference latency.
  - Implement `src/reporting/report_generator.py` formatting structured clinical/technical reports in Markdown.

### Stage 9: One-Command Pipeline (`run_pipeline.py`) & Verification Suite
- **Tasks:**
  - Create `run_pipeline.py` CLI interface:
    ```bash
    python run_pipeline.py --input data/raw/synthetic_mri.nii.gz --output outputs/ --mode synthetic
    ```
  - Run full integration test suite verifying end-to-end execution without errors.

### Stage 10: Final Documentation, Verification Log & Demo
- **Tasks:**
  - Update `README.md` with complete usage instructions and environment prerequisites.
  - Finalize `outputs/logs/implementation_status.md`.
  - Provide sample reproducible demo execution commands and output verification reports.
