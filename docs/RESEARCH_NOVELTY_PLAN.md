# Research-Oriented Implementation Plan: MedAgent-X
**Objective:** Evolve MedAgent-X from a standard nnU-Net wrapper into a novel, quality-gated, resource-aware, and uncertainty-informed agentic pipeline.

*Note on constraints:* While this plan's initial prompt assumed real inference was unverified and expert masks were missing, our most recent execution logs confirm that **expert masks are downloaded** and **real nnU-Net inference successfully completed** (Dice 0.86, VRAM 1.74GB on `DUKE_001_0002.nii.gz`). The baseline is proven; this document outlines the scientific contributions beyond that baseline.

---

## 1. Static Audit of Existing Codebase
- **Implemented:** 
  - `NiftiHandler`: Loading/saving 3D NIfTI arrays and headers.
  - `RuleCoordinator`: Deterministic pipeline orchestration (QA -> Inference -> Metrics).
  - `HardwareMonitor`: Telemetry tracking (RAM, VRAM, Duration).
  - `MetricsCalculator`: Standard evaluation (Dice, IoU, Recall, Precision).
  - `SyntheticSegmenter` & Synthetic Scenarios: Failure-mode stress testing framework.
  - `nnunet_wrapper`: VRAM-constrained inference execution.
- **Partially Implemented / Standard Integrations:** 
  - The current pipeline strictly follows a standard nnU-Net execution path. The "adaptive" aspect is limited to failing gracefully or using CPU fallback if VRAM is exceeded. 
- **Missing Features (The Novelty Gap):** 
  - Probabilistic uncertainty estimation (Monte Carlo Dropout or Ensembling).
  - Dynamic quality-gating (refusing to segment if QA fails SNR/artifact thresholds).
  - Human-in-the-loop routing (flagging low-confidence predictions for MedSAM/Human review).

## 2. Differentiating MedAgent-X from AGENT-DIFF-X
**Standard Integrations (Not Novel):**
- Running nnU-Net for 3D segmentation.
- Calculating Dice scores and saving NIfTI files.
- Basic GPU memory tracking.

**Genuine Potential Contributions (Novelty):**
1. **Dynamic Quality Gating:** AGENT-DIFF-X focuses on *efficient* segmentation. MedAgent-X introduces a "Reject Option". If the input MRI fails the structural QA check, the pipeline halts *before* wasting VRAM.
2. **Uncertainty-Informed Routing:** Instead of accepting every nnU-Net output as truth, MedAgent-X calculates voxel-level uncertainty. High-uncertainty cases are automatically routed to a "Review Agent" (Human or MedSAM), creating a safety net for edge-device deployment where clinical trust is paramount.

## 3. Module Contracts (The Agentic Pipeline)
- **QA Module (Input Gate):** 
  - *Contract:* Receives raw NIfTI. Returns a `Pass/Fail` flag and a `Confidence Score` based on SNR, spacing anomalies, and affine mismatches.
- **Resource Module (Hardware Gate):** 
  - *Contract:* Receives hardware specs. Returns an execution strategy (`GPU_Full`, `GPU_Tiled`, `CPU_Fallback`).
- **Segmentation Module (Worker):** 
  - *Contract:* Receives execution strategy and NIfTI. Returns predicted mask and (crucially) an `Uncertainty Map` (e.g., softmax entropy).
- **Reliability/Review Module (Output Gate):** 
  - *Contract:* Receives mask and uncertainty map. If uncertainty > threshold, routes to `Human Review Flag` or `MedSAM Refinement`.
- **Reporting Module:** 
  - *Contract:* Aggregates QA, Telemetry, Metrics, and Routing decisions into an immutable JSON ledger.

## 4. Proposed Measurable Experiments
- **Experiment 1 (Resource Efficiency):** Compare total pipeline execution time and VRAM usage on the full MAMA-MIA dataset *with* vs *without* the QA Gate (proving that dropping bad scans early saves X% of compute time on edge devices).
- **Experiment 2 (Safety via Uncertainty):** Correlate pipeline uncertainty scores with false-positive rates (using the synthetic scenarios). Prove that the "Review Routing" catches 90%+ of total failure cases automatically.

## 5. Technology Roadmap (When to add advanced tools)
- **Phase 1 (Current):** Establish Uncertainty & Quality Gating (Pure Python/NumPy).
- **Phase 2 (XAI):** Integrate **Grad-CAM / SHAP**. Add this *after* the Reliability Module is built, using Grad-CAM specifically to explain *why* a case was routed for Human Review.
- **Phase 3 (Refinement):** Integrate **MedSAM**. Add this as the designated "Review Agent" for high-uncertainty boundaries. Requires transitioning to MONAI transforms for tensor compatibility.
- **Phase 4 (Orchestration):** Integrate an **LLM** (e.g., Llama-3). Replace the deterministic `RuleCoordinator` with an LLM that reads the JSON ledger and writes a natural language clinical report.

---

## 6. Phase 1 Implementation Plan (Next Steps)
**Goal:** Implement Uncertainty Estimation and the Reliability Routing Gate.

1. **Files to Modify:**
   - `src/models/nnunet_wrapper.py`: Enable `save_probabilities=True` during inference.
   - `src/evaluation/uncertainty_calculator.py` (New): Create a script to calculate softmax entropy from nnU-Net probabilities.
   - `src/coordinator/rule_coordinator.py`: Add logic to route the case to a "Review Queue" if mean entropy exceeds a set threshold.
2. **Acceptance Criteria:**
   - The pipeline outputs an `uncertainty_map.nii.gz` alongside the prediction.
   - The `inference_report.json` includes a boolean `requires_human_review` flag based on the uncertainty threshold.
3. **Manual Execution Command:**
   - (To be provided upon completion of code modifications).
