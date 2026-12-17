# Model Compatibility Report
**Project:** MedAgent-X  
**Workspace:** `E:\Medagentx`  
**Report date:** 2026-10-10  
**Checkpoint:** `models/nnunet/full_image_dce_mri_tumor_segmentation/`  
**Dataset:** MAMA-MIA (local copy at `data/raw/MAMA-MIA/`)

> [!IMPORTANT]
> This report is based on static file inspection only. No model weights have been loaded and no inference has been run. Items marked **[VERIFIED]** have direct evidence from inspected files. Items marked **[UNCONFIRMED]** require additional evidence before inference can proceed.

---

## 1. Model Architecture Summary

| Property | Value | Evidence |
|---|---|---|
| Framework | nnU-Net v2 | `nnunet_wrapper.py` uses `nnunetv2.inference.predict_from_raw_data.nnUNetPredictor` |
| Model name | `full_image_dce_mri_tumor_segmentation` | Directory name and zip filename |
| Dataset name | `Dataset105_full_image` | `plans.json` — VERIFIED |
| Plans name | `nnUNetPlans` | `plans.json` — VERIFIED |
| Input channels | **1** (labelled `"T1"`) | `dataset.json` — VERIFIED |
| Output labels | `{background: 0, tumor: 1}` | `dataset.json` — VERIFIED |
| numTraining | 6,941 | `dataset.json` — VERIFIED |
| Configurations | `2d`, `3d_fullres` | `plans.json` — VERIFIED |
| 3D patch size | [128, 128, 128] | `plans.json` — VERIFIED |
| 3D spacing | [1.0, 1.0, 1.0] mm | `plans.json` — VERIFIED |
| Normalization | `ZScoreNormalization` (nnU-Net default for MRI) | INFERRED from nnU-Net v2 convention |
| Folds | 0, 1, 2, 3, 4 | Directory listing — VERIFIED |
| Checkpoint size | ~239.46 MB each | File size — VERIFIED |
| Weights loaded/validated | ❌ NOT TESTED | Requires `verify_checkpoint_and_input.py` |

---

## 2. MAMA-MIA Input Requirements vs. Model Expectations

### 2.1 Channel Count

| Aspect | Model expects | Dataset provides | Compatible? |
|---|---|---|---|
| Input channels | **1** | Up to **5** per case (`_0000`–`_0004`) | ⚠️ Requires channel selection |

The model accepts a **single MRI volume**. The correct channel must be selected from the 5 available MAMA-MIA sequences.

### 2.2 Spacing

| Aspect | Model expects | Dataset provides | Compatible? |
|---|---|---|---|
| Target spacing | [1.0, 1.0, 1.0] mm | Varies: e.g. (0.804, 0.804, 1.1) for DUKE_001 | ⚠️ Resampling required |

nnU-Net v2 performs **automatic resampling** during preprocessing. This is handled internally and does not require manual intervention. No incompatibility — nnU-Net expects to resample.

### 2.3 Orientation

| Aspect | Model (assumed) | Dataset provides | Compatible? |
|---|---|---|---|
| Orientation | Standard neurological or radiological | LAI (Left-Anterior-Inferior) for all 6 inspected cases | ✅ Consistent |

All 6 inspected MAMA-MIA cases share the same LAI orientation. nnU-Net handles orientation internally.

### 2.4 Data Type

| Aspect | Model expects | Dataset provides | Compatible? |
|---|---|---|---|
| Data format | `.nii.gz` | `.nii.gz` | ✅ PASS |
| Input list format | `[[path_to_channel_0]]` | `.nii.gz` files available | ✅ Compatible once channel selected |

---

## 3. Critical Unresolved: Which Channel Maps to "T1"?

The model's `dataset.json` labels its single input channel `"T1"`. This is ambiguous in the context of DCE-MRI, where all sequences are T1-weighted.

### MAMA-MIA Channel Convention (INFERRED, NOT VERIFIED)

Based on the MAMA-MIA dataset paper (Fowler et al.) and the file naming convention:

| Suffix | Likely sequence |
|---|---|
| `_0000` | Pre-contrast T1 |
| `_0001` | Early post-contrast T1 (DCE Phase 1) |
| `_0002` | Peak post-contrast T1 (DCE Phase 2) — most common "T1 post-contrast" |
| `_0003` | Late post-contrast T1 (DCE Phase 3) |
| `_0004` | T2-weighted (optional; missing in ~26% of cases) |

### Reasoning for Channel Selection

The model is named `full_image_dce_mri_tumor_segmentation`. DCE (Dynamic Contrast Enhanced) MRI typically highlights enhancing tumours at the **peak post-contrast phase**. If the model was trained on peak post-contrast images:

- **`_0001` or `_0002` is the most likely candidate.**
- `_0004` (T2) is excluded by elimination — it is often absent and the model label says "T1".
- `_0000` (pre-contrast) would show minimal enhancement and is unlikely to be the primary input for tumour detection.

**This remains an INFERENCE. Verification is required.**

### How to Verify

1. **Check `patient_info_files/`** — may contain a CSV with sequence labels per case.
2. **Check the MAMA-MIA Synapse dataset page** for official channel documentation.
3. **Inspect the `nnUNet_pretrained_weights` zip** (if safely extractable) — it may contain a README or dataset description.
4. **Check the model's own dataset fingerprint** at `models/nnunet/.../dataset_fingerprint.json` — may contain intensity statistics that can be compared against specific channels.

---

## 4. Current `nnunet_wrapper.py` Assessment

**[VERIFIED by code inspection]**

```python
# nnunet_wrapper.py — key behaviour
input_list = [[str(input_file)]]   # Single-channel convention ✅
checkpoint_name = "checkpoint_final.pth"  # Uses final checkpoint ✅
use_mirroring = False               # TTA disabled — saves VRAM ✅
tile_step_size = 0.75               # Slight overlap for boundary quality ✅
device = cuda if available, else cpu
```

**Identified issues:**

| Issue | Severity | Location |
|---|---|---|
| `import torch` at top level | MEDIUM | `nnunet_wrapper.py` line 8 — imports torch even if wrapper is never used |
| `import nnunetv2` attempted at top level | MEDIUM | Lines 11–14 — guarded by try/except but still executes on import |
| No validation that input file is single-channel | LOW | Could silently pass a 4D file |

---

## 5. Current `rule_coordinator.py` — Confirmed Bugs

**[VERIFIED by code inspection]**

### Bug 1: `gt_data` NameError — HIGH severity

```python
# rule_coordinator.py line 52:
SliceOverlayVisualizer.generate_triplanar_figure(
    data, pred_data, gt_data if gt_mask else None, viz_path
)
# gt_data is only defined inside the if-block on line 39.
# If gt_mask is None or the file doesn't exist, gt_data is UNDEFINED here.
# This raises NameError on every call without a valid gt_mask.
```

### Bug 2: Module-level nnU-Net import — MEDIUM severity

```python
# rule_coordinator.py line 4:
from src.models.nnunet_wrapper import NnUnetSegmenter
# This executes on ANY import of RuleCoordinator, even in synthetic mode.
```

### Bug 3: `hardware_monitor.py` unconditional torch import — LOW-MEDIUM severity

```python
# hardware_monitor.py line 7:
import torch
# Importing HardwareMonitor anywhere pulls in torch.
```

---

## 6. Inference Readiness Checklist

| Requirement | Status | Evidence |
|---|---|---|
| Model checkpoint files present | ✅ VERIFIED | 5 folds × 239 MB |
| Model plans and config JSON present | ✅ VERIFIED | `plans.json`, `dataset.json` inspected |
| nnunetv2 package installed | ⚠️ ASSUMED | Wrapper imports it; not independently verified |
| torch with CUDA available | ⚠️ ASSUMED | Was available in earlier session; not re-verified |
| Input channel selection confirmed | ❌ NOT ESTABLISHED | Critical blocker |
| Input case selected with valid NIfTI | ✅ DUKE_001 is a good candidate | VERIFIED — all 5 channels present |
| Expert mask available for DUKE_001 | ⚠️ NOT TESTED | Segmentation folder exists; specific file not confirmed |
| Coordinator gt_data bug fixed | ❌ NOT YET FIXED | Source code confirms bug |
| Coordinator lazy import implemented | ❌ NOT YET FIXED | Source code confirms issue |
| Output directory writable | ⚠️ ASSUMED | No write test run |

---

## 7. Recommended Inference Case

**DUKE_001** is the recommended candidate for first real inference:

- All 5 channels present (complete case)
- Valid NIfTI headers confirmed (shape, spacing, affine)
- LAI orientation consistent
- Spacing: (0.804, 0.804, 1.1) — close to model's target 1.0 mm (nnU-Net will resample)
- Shape: (448, 448, 160) — large volume, confirm VRAM is sufficient

**VRAM requirement estimate:** The 3d_fullres configuration uses a 128³ patch. For a 448×448×160 input with sliding window inference at step 0.75, approximate peak VRAM is 4–6 GB. The RTX 3050 has 6 GB. This is tight but may work with TTA disabled (already set in wrapper).

---

## 8. Compatibility Decision

**Inference CANNOT proceed until the channel mapping is confirmed.**

Once the channel mapping is verified (e.g., `_0001` = DCE peak post-contrast = "T1" in model convention), the following sequence is safe:

1. Fix coordinator bugs (gt_data NameError, lazy import)
2. Run `verify_checkpoint_and_input.py` to load fold_0 weights and confirm layer dimensions
3. Prepare DUKE_001 with the correct channel as `[[path_to_DUKE_001_000X.nii.gz]]`
4. Run inference on DUKE_001 only
5. Validate output label values and alignment

**Do not skip step 1 — the coordinator bug will crash every real-data run.**
