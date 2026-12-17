# MedAgent-X — Verified Implementation Plan & Development Roadmap

> **Project:** MedAgent-X: A Multi-Agent Adaptive Edge AI Framework for Explainable 3D Breast Tumor Segmentation on Consumer Edge Devices  
> **Workspace:** `F:\Medagentx`  
> **Target Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM) | Windows 11  
> **Plan Scope:** Validated bug fixes, end-to-end integration, controlled research experiments, uncertainty calibration, and final demo readiness.

---

## 1. Current Baseline & Confirmed Gaps

### Verified Working Core (`src/`)
- `src/io/nifti_handler.py` (`NiftiHandler`) — NIfTI loading/saving with `uint8` binary casting.
- `src/preprocessing/quality_checker.py` (`QualityChecker`) — 6-point pre-inference structural QA gate.
- `src/preprocessing/normalizer.py` (`Normalizer`) — Foreground Z-score normalization (standalone; nnU-Net uses `DefaultPreprocessor`).
- `src/models/nnunet_wrapper.py` (`NnUnetSegmenter`) — VRAM-constrained `nnU-Net v2` inference (~1.7 GB peak VRAM on 6 GB RTX 3050).
- `src/models/synthetic_segmenter.py` (`SyntheticSegmenter`) — PyTorch-free threshold baseline.
- `src/uncertainty/uncertainty_map.py` (`UncertaintyMap`) — Normalized voxel-wise Shannon entropy from softmax `.npz` + boundary heuristic fallback.
- `src/evaluation/metrics_calculator.py` (`MetricsCalculator`) — 3D Dice, IoU, Precision, Recall/Sensitivity, Specificity, and volume ($\text{cm}^3$).
- `src/explainability/slice_overlay.py` (`SliceOverlayVisualizer`) — Tri-planar contour overlay PNGs.
- `src/visualization/mri_3d_comparison.py` (`MRI3DComparisonVisualizer`) & `scripts/show_3d_interactive.py` — Dark-theme slice comparisons & interactive 3D `ax.voxels()` viewer.
- `src/reporting/report_generator.py` (`ReportGenerator`) — Markdown + JSON technical report writer.

### Confirmed Blockers & Bugs to Fix
1. **Broken `.venv`:** `.venv/pyvenv.cfg` points to `D:\NIt\python.exe` and `E:\Medagentx\.venv`, causing `.\.venv\Scripts\python.exe` to fail on `F:\Medagentx`.
2. **Hardcoded `E:\Medagentx` paths:** Present in 9 scripts (`run_real_inference_demo.py`, `run_batch_inference.py`, `test_coordinator_synthetic.py`, `verify_checkpoint_and_input.py`, `check_duke_phases.py`, `download_expert_masks.py`, `generate_multicase_slide.py`, `generate_presentation.py`, `generate_uncertainty_map_visualizations.py`).
3. **`run_pipeline.py` integration bugs:**
   - Treats returned `dict` from `RuleCoordinator.process_case()` as a boolean (`if not success:`).
   - Does not pass `save_probabilities=True` or `mode=args.mode` to `RuleCoordinator`.
   - Imports `ReportGenerator` but never calls it; `--mode batch` is unimplemented.
4. **`tests/test_core.py` shape mismatch:** Line 42 asserts `(128, 128, 64)`, while `tests/create_synthetic_mri.py` generates `(256, 256, 96)`.
5. **`RuleCoordinator` limitations:**
   - `Path(input_mri).stem` leaves `.nii` in `case_id` for `.nii.gz` files.
   - Hardcodes `fold=0` with no `folds`, `use_tta`, or `tile_step_size` options.
6. **`HardwareMonitor` CPU % bug:** `psutil.cpu_percent(interval=None)` in `stop()` is unprimed at `start()`.
7. **`ReportGenerator` omission:** Does not write `uncertainty_summary`, `requires_human_review`, or `review_reasons`.
8. **Uncalibrated uncertainty triage:** Thresholds (`0.30` / `0.15`) missed `DUKE_021` (`Dice=0.3801`, `mean_entropy_in_tumor=0.2804`), and `high_entropy_fraction` is diluted by background zeros.

---

## 2. Prioritized Task Checklist

### Priority 1: Critical Fixes (Unblock Execution)
- [ ] **P1-1:** Rebuild or repair `.venv` on `F:\Medagentx` (Python 3.11 + `torch` CUDA + `nnunetv2` + `requirements_phase1.txt` + `psutil`).
  - *Verify:* `.\.venv\Scripts\python.exe -c "import torch, nnunetv2; print(torch.cuda.is_available())"`
- [ ] **P1-2:** Replace all hardcoded `E:\Medagentx` paths in `scripts/*.py` with `Path(__file__).resolve().parent.parent`-relative paths.
  - *Verify:* `Select-String -Path scripts\*.py -Pattern "E:\\Medagentx|E:/Medagentx"` returns 0 matches.
- [ ] **P1-3:** Fix `run_pipeline.py` to pass `mode` and `save_probabilities=True`, check `result["status"] == "SUCCESS"`, support `batch` mode (or remove unused choice), and invoke `ReportGenerator.generate()`.
  - *Verify:* Run CLI on synthetic & `DUKE_001` cases cleanly.
- [ ] **P1-4:** Update `tests/test_core.py` line 42 to expect `(256, 256, 96)`.
  - *Verify:* `.\.venv\Scripts\python.exe -m unittest tests/test_core.py -v` passes 100%.

### Priority 2: Core Pipeline Completion
- [ ] **P2-1:** Fix `case_id` `.nii` stripping in `src/coordinator/rule_coordinator.py` and expose `fold`, `use_tta`, and `tile_step_size` parameters.
- [ ] **P2-2:** Extend `src/reporting/report_generator.py` to include `uncertainty_summary`, `requires_human_review`, and `review_reasons` in both `.md` and `.json` outputs, and wire it into `RuleCoordinator` / `run_pipeline.py`.
- [ ] **P2-3:** Prime `psutil.cpu_percent(interval=None)` in `HardwareMonitor.start()` (`src/monitoring/hardware_monitor.py`).
- [ ] **P2-4:** Add automatic `torch.cuda.OutOfMemoryError` → CPU fallback inside `NnUnetSegmenter` (`src/models/nnunet_wrapper.py`) to fulfill adaptive edge execution.

### Priority 3: Research Experiments (Matched Cohort)
- [ ] **P3-1 — Multi-Center Cohort Evaluation:** Run 20–30 MAMA-MIA `_0002` cases spanning `DUKE`, `ISPY1`, `ISPY2`, `NACT` via `scripts/run_multicase_benchmark.py`. Record Dice, IoU, entropy, VRAM, latency, and triage flags.
- [ ] **P3-2 — Paired Ablations (5–10 matched cases):**
  - Single-fold (`fold=0`) vs. 5-fold ensemble (`folds=all`).
  - TTA disabled (`use_mirroring=False`) vs. enabled (`True`).
  - Sliding window `tile_step_size=0.75` vs. `0.5`.
- [ ] **P3-3 — QA-Gate & Robustness Experiments:**
  - Measure QA-gate rejection latency & `0 MB` GPU savings on invalid/corrupted inputs.
  - Run synthetic image-quality degradation (Gaussian noise / contrast attenuation) to plot Dice degradation vs. entropy rise.

### Priority 4: Research Improvements
- [ ] **P4-1 — Uncertainty Calibration:** Compute `high_entropy_fraction` within a dilated tumor ROI (avoiding background dilution) and run ROC/Youden's $J$ analysis on P3-1 results to calibrate $\tau^*$ (targeting failure detection such as `DUKE_021`).
- [ ] **P4-2 — Spatial Entropy Explainability:** Add an entropy heatmap overlay panel to `SliceOverlayVisualizer.generate_triplanar_figure()` (`src/explainability/slice_overlay.py`).

### Priority 5: Final Demonstration & Documentation
- [ ] **P5-1:** Verify `scripts/show_3d_interactive.py` and `scripts/live_presentation_demo.py` end-to-end on `F:\Medagentx`.
- [ ] **P5-2:** Update `README.md` and `docs/FINAL_VALIDATION_REPORT.md` with calibrated metrics, hardware benchmarks, and explicit `Dataset105_full_image` data-leakage disclosure; make initial clean Git commits.

---

## 3. Phased Execution Roadmap

| Phase | Focus | Tasks | Completion Criteria |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Fix Environment & Paths | P1-1, P1-2, P1-3 | `.venv` active with CUDA; `run_synthetic_pipeline.py` & `run_pipeline.py --mode synthetic` succeed. |
| **Phase 2** | Validate Modules & Unit Tests | P1-4, P2-3 | All tests in `tests/test_core.py` pass; telemetry reports accurate CPU/RAM/VRAM. |
| **Phase 3** | End-to-End Integration | P2-1, P2-2, P2-4 | Single `run_pipeline.py` command runs QA → nnU-Net → Entropy → Review → Metrics → Viz → `.md`/`.json` report. |
| **Phase 4** | Research Experiments | P3-1, P3-2, P3-3 | Matched-cohort JSON/CSV results and paired ablation tables saved in `outputs/reports/`. |
| **Phase 5** | Uncertainty & Triage Calibration | P4-1 | Calibrated $\tau^*$ validated via ROC-AUC against segmentation failures (`Dice < 0.70`). |
| **Phase 6** | 3D & Explainability Validation | P4-2, P5-1 | Tri-planar entropy overlays and interactive 3D viewer render cleanly. |
| **Phase 7** | Final Docs & Git Hygiene | P5-2 | Updated documentation, leakage disclosure, and clean Git commit history. |

---

## 4. Suggested Team Allocation

- **Teammate 1 (Systems & Integration):** P1-1, P1-2, P1-3, P2-1, P2-2, P2-4
- **Teammate 2 (Testing, Telemetry & Visualization):** P1-4, P2-3, P4-2, P5-1
- **Teammate 3 (Experiments, Calibration & Docs):** P3-1, P3-2, P3-3, P4-1, P5-2

---

## 5. Out-of-Scope / Not Recommended for Current Timeline

- **SHAP / 3D Grad-CAM:** High compute/implementation cost for sliding-window 3D `PlainConvUNet`; spatial entropy maps already provide voxel-level uncertainty explainability.
- **MedSAM Integration / MONAI Rewrite / Local LLM Orchestrator:** Adds heavy VRAM contention on a 6 GB GPU and risks destabilizing the core Edge AI + Uncertainty Triage contribution.
