# Synthetic Pipeline Limitations
**Project:** MedAgent-X

The synthetic MRI generation pipeline was built to stress-test the `RuleCoordinator`, preprocessing agents, metrics calculator, and visualization tools without requiring a GPU or the massive nnU-Net model. 

While technically complete, the synthetic data has fundamental limitations and **must never be presented as real clinical performance.**

### 1. Biological and Anatomical Realism
- **Tissue Contrast**: The synthetic MRI uses simplified Gaussian noise distributions (e.g., mean 120, std 15 for background tissue) rather than simulating true T1/T2 relaxation times or realistic fat/glandular tissue distributions.
- **Tumor Morphology**: Synthetic tumors are generated using mathematically defined ellipsoids or geometric intersections. They lack the chaotic, spiculate, or necrotic features of true malignancies.
- **Absence of Artifacts**: The synthetic pipeline does not model realistic MRI artifacts such as patient motion, chemical shift, or susceptibility artifacts.

### 2. Clinical Evaluation
- **Not a measure of model accuracy**: The synthetic segmentation agent is a hard-coded geometric thresholding script, not a learned neural network. It is designed to intentionally simulate specific failure modes (e.g., mislocalization, partial masks) to test the `RuleCoordinator`'s error handling.
- **No Pathological Complete Response (pCR) tracking**: The synthetic data does not include longitudinal post-treatment imaging.

### 3. Purpose
The synthetic pipeline successfully proves that MedAgent-X can:
1. Orchestrate a modular image-processing workflow.
2. Gracefully handle errors like missing files, empty masks, and NaN values.
3. Compute accurate volumetric metrics (Dice, IoU, Precision, Recall).
4. Generate tri-planar overlays and JSON reporting.

**For real inference and clinical claims, the pipeline must be run in `mode="real"` using the MAMA-MIA dataset and the `full_image_dce_mri_tumor_segmentation` nnU-Net checkpoint.**
