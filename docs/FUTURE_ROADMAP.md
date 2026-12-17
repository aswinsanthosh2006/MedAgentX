# Future Roadmap: MedAgent-X Evolution
**Based on AGENT-DIFF-X and foundational AI healthcare literature.**

Now that the core baseline pipeline (adaptive hardware-aware inference using nnU-Net on consumer edge devices) is fully operational and validated, the next phase of development will focus on the "Explainable" and true "Multi-Agent" aspects of the framework, as outlined in the *AGENT-DIFF-X* reference architecture.

---

## Phase 9: Explainable AI (XAI) Integration
*References: Grad-CAM (Selvaraju et al., 2017) & SHAP (Lundberg & Lee, 2017)*

**Objective:** Move beyond a "black box" prediction by providing clinicians with visual and quantitative explanations for *why* a region was classified as a tumor.

**Implementation Steps:**
1. **Grad-CAM for 3D CNNs:**
   - Implement a `GradCamAgent` that hooks into the nnU-Net PyTorch architecture.
   - Extract gradients from the final convolutional layers during inference.
   - Generate a 3D heatmap overlaid on the MRI to highlight regions of highest activation (attention) that drove the segmentation decision.
2. **SHAP Value Analysis:**
   - Implement a `ShapAgent` for feature-level attribution (e.g., assessing how different MRI sequences or specific voxel intensities contributed to the prediction).
3. **Clinical Explanation Report:**
   - Update the `RuleCoordinator` to generate an explainability report (JSON + Heatmap images) alongside the standard metrics.

## Phase 10: Foundation Models & Interactive Refinement
*References: MedSAM (Ma et al., 2024) & MONAI (Cardoso et al., 2022)*

**Objective:** Leverage foundation models to handle edge cases or allow human-in-the-loop refinement of nnU-Net predictions.

**Implementation Steps:**
1. **MedSAM Agent Integration:**
   - Integrate the Segment Anything in Medical Images (MedSAM) model as a secondary, specialized agent.
   - Use nnU-Net's prediction as a "bounding box" prompt for MedSAM to refine tumor boundaries, particularly in ambiguous, low-contrast regions.
2. **MONAI Preprocessing/Postprocessing:**
   - Transition custom NumPy/SciPy preprocessing scripts (like the ones currently in `quality_checker.py` and `normalizer.py`) to highly optimized, GPU-accelerated MONAI transforms.
   - Utilize MONAI's ensemble methods if evaluating multiple folds of the nnU-Net model.

## Phase 11: True Multi-Agent Orchestration (LLM Integration)
*Reference: AGENT-DIFF-X (Alhassan et al., 2025)*

**Objective:** Evolve the current deterministic `RuleCoordinator` into an intelligent, LLM-backed Multi-Agent system.

**Implementation Steps:**
1. **Agent Roles:**
   - **Data QA Agent:** Analyzes image headers, spacing, and SNR, deciding if the image needs denoising.
   - **Resource Agent:** Monitors the RTX 3050 VRAM. If VRAM is constrained, it commands the system to use CPU fallback or downsample the image. (Currently hardcoded, will become dynamic).
   - **Diagnostic Agent:** Runs the nnU-Net inference and MedSAM refinement.
   - **Review Agent:** Compares XAI heatmaps against segmentations to flag "low confidence" predictions.
2. **LLM Decision Engine:**
   - Integrate a lightweight local LLM (e.g., Llama-3-8B-Instruct via Ollama or vLLM) to parse agent reports and output final clinical summaries in natural language.

---

## Next Immediate Steps for the Developer (Post-Demo)
1. **Literature Review:** Review the MedSAM architecture and how to prompt it using bounding boxes generated from our current nnU-Net baseline.
2. **Environment Update:** Install `monai` and `captum` (for SHAP/Grad-CAM) into the `.venv`.
3. **Module Creation:** Create a new directory `src/xai/` and begin drafting `gradcam_generator.py`.
