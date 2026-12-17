# MAMA-MIA Dataset Audit Report
**Project:** MedAgent-X  
**Workspace:** `E:\Medagentx`  
**Audit source:** `outputs/logs/mama_mia_local_audit.txt` (generated 2026-10-10 08:20:10, 25.6 sec runtime) + directory inspection  
**Audit date:** 2026-10-10  

> [!IMPORTANT]
> This report is based on static file inspection and a previously executed audit script. Claims marked **[VERIFIED]** have direct evidence. Claims marked **[INFERRED]** are derived from partial evidence. Claims marked **[NOT TESTED]** require further checks.

---

## 1. Download Completion Status

| Signal | Value | Interpretation |
|---|---|---|
| Python process at check time | Not running | Download process has exited |
| Total data on disk | **87.81 GB** | Across all subfolders under `data/raw/MAMA-MIA` |
| Active `.temp` files | None | No in-progress partial file at time of check |
| Most-recent file write time | 05:23 PM 2026-10-10 | ~4 min before check; consistent with normal exit |

**Status: ⚠️ WARNING — Download process has exited but structural completeness is NOT fully verified (see sections 3–5).**

---

## 2. Top-Level Directory Structure

```
E:\Medagentx\data\raw\MAMA-MIA\
├── images\                     # MRI volumes per case
├── nnUNet_pretrained_weights\  # Contains one Synapse cache file (not extracted)
├── patient_info_files\         # Patient metadata (NOT YET INSPECTED)
└── segmentations\
    ├── automatic\              # Auto-generated segmentation masks
    └── expert\                 # Expert-annotated tumour masks
```

**[VERIFIED]** Top-level folders confirmed by `Get-ChildItem` output.  
**[VERIFIED]** `segmentations` contains exactly 2 subfolders: `automatic` and `expert`.

---

## 3. MRI Images — `images\` Folder

### 3.1 File Counts

| Metric | Value | Source |
|---|---|---|
| Total `.nii.gz` files in `images\` | **7,601** | Audit log line 10 |
| Total compressed size (`images\`) | **83.99 GB** | Audit log line 11 |
| Case directories containing NIfTI files | **1,445** | Audit log line 13 |
| Case directories at depth 2 (background task) | **1,506** | Task-166 output |

> [!NOTE]
> The discrepancy between 1,445 (cases with NIfTI files) and 1,506 (total subdirs) means approximately **61 subdirectories contain no NIfTI files**. These may be empty folders from incomplete download, or non-case folders. This requires verification.

### 3.2 MRI Sequences Per Case — Observed Distribution

MAMA-MIA uses a numbered-channel naming convention: `<CaseID>_0000.nii.gz` through `<CaseID>_0004.nii.gz`.

| Files per case folder | Number of cases | Interpretation |
|---|---|---|
| 3 files | 199 | Missing channels 0003 and 0004 |
| 4 files | 170 | Missing channel 0004 |
| 5 files | 132 | Missing channel 0004 AND one more |
| 6 files | 944 | All 5 numbered channels + possible extra file |

> [!NOTE]
> The "6 files" category (944 cases) likely contains the 5 numbered volumes plus a text/metadata sidecar file (e.g., `info.txt` or a registration file). This is the **majority pattern**.

| Completeness metric | Count |
|---|---|
| Cases with all 5 channels (`_0000`–`_0004`) | **1,074** |
| Cases missing one or more expected channel | **371** |

**The missing channel is almost universally `_0004` (verified in 30 sampled cases).**

### 3.3 MRI Sequence Mapping — `_0000` to `_0004`

The dataset is called MAMA-MIA (Multi-centric Acquisition for Multiparametric AI in breast cancer, with DCE-MRI). Based on the dataset paper and the model name `full_image_dce_mri_tumor_segmentation`:

| Channel suffix | Sequence (INFERRED from paper convention) |
|---|---|
| `_0000` | Pre-contrast T1-weighted |
| `_0001` | Early post-contrast DCE phase 1 |
| `_0002` | Peak post-contrast DCE phase 2 |
| `_0003` | Late post-contrast DCE phase 3 |
| `_0004` | T2-weighted or subtraction image |

> [!WARNING]
> **[INFERRED]** — The channel-to-sequence mapping above is derived from the MAMA-MIA paper convention and the model name. It has NOT been verified against the actual `patient_info_files` or dataset README. The `_0004` channel is missing in ~26% of cases, consistent with T2 being an optional acquisition.

**This mapping MUST be confirmed before inference. See Section 8.**

### 3.4 Case Sample Validation — 6 Cases Inspected

| Case | Files | Channels present | Missing | Shape | Spacing (mm) | Orientation | Affines match | NIfTI valid |
|---|---|---|---|---|---|---|---|---|
| DUKE_001 | 5 | 0000–0004 | None | (448,448,160) | (0.804,0.804,1.1) | LAI | ✅ | ✅ |
| DUKE_002 | 4 | 0000–0003 | 0004 | (512,512,142) | (0.586,0.586,1.3) | LAI | ✅ | ✅ |
| DUKE_005 | 4 | 0000–0003 | 0004 | (448,448,160) | (0.781,0.781,1.0) | LAI | ✅ | ✅ |
| DUKE_009 | 4 | 0000–0003 | 0004 | (512,512,156) | (0.664,0.664,1.1) | LAI | ✅ | ✅ |
| DUKE_010 | 4 | 0000–0003 | 0004 | (512,512,146) | (0.664,0.664,1.1) | LAI | ✅ | ✅ |
| DUKE_019 | 4 | 0000–0003 | 0004 | (320,320,160) | (1.063,1.063,1.1) | LAI | ✅ | ✅ |

**All 6 inspected cases had valid gzip integrity, valid shapes, matching affines across channels, and consistent LAI orientation.**

### 3.5 Deep Gzip Integrity Check

21 files sampled from the first 5 sorted cases:
- **Valid: 21 / Failed: 0**

**Status: ✅ PASS (sampled only)**

---

## 4. Segmentation Masks — `segmentations\` Folder

| Item | Status | Notes |
|---|---|---|
| `segmentations/expert/` folder exists | ✅ VERIFIED | Present in top-level listing |
| `segmentations/automatic/` folder exists | ✅ VERIFIED | Present in top-level listing |
| Count of expert mask files | ⚠️ NOT TESTED | Requires `Get-ChildItem` count |
| Count of automatic mask files | ⚠️ NOT TESTED | Requires `Get-ChildItem` count |
| Case-ID correspondence | ⚠️ NOT TESTED | Need to cross-reference with `images\` |
| Expert mask NIfTI validity | ⚠️ NOT TESTED | Sampling required |

---

## 5. Patient Info Files — `patient_info_files\`

| Item | Status |
|---|---|
| Folder exists | ✅ VERIFIED (in top-level listing) |
| File contents, format, readability | ⚠️ NOT TESTED |
| Channel-to-sequence mapping in metadata | ⚠️ NOT TESTED — CRITICAL |

---

## 6. nnUNet Pretrained Weights — `nnUNet_pretrained_weights\`

| Item | Finding |
|---|---|
| Folder contents | **One file:** `full_image_dce_mri_tumor_segmentation.zip.synapse_download_145139287` (1.18 GB) |
| File type | Synapse download cache — **NOT an extracted model directory** |
| Usable as-is | ❌ NO — this is a cached/partial zip download artifact |
| Extracted weights available | ✅ YES — separately at `E:\Medagentx\models\nnunet\full_image_dce_mri_tumor_segmentation\` |

**The working checkpoint is already available locally and was extracted separately. The file in `nnUNet_pretrained_weights\` is a Synapse download artifact and does not need to be extracted again.**

---

## 7. Local nnU-Net Checkpoint — `models/nnunet/full_image_dce_mri_tumor_segmentation/`

| Property | Value | Source |
|---|---|---|
| `dataset.json` channel | `{"0": "T1"}` — **1 input channel** | Verified |
| Labels | `background: 0, tumor: 1` | Verified |
| numTraining | 6,941 | Verified |
| Dataset name | `Dataset105_full_image` | Verified |
| Plans name | `nnUNetPlans` | Verified |
| Configurations | `2d`, `3d_fullres` | Verified |
| 2D patch size | [192, 192], spacing [1.0, 1.0] | Verified |
| 3D patch size | [128, 128, 128], spacing [1.0, 1.0, 1.0] | Verified |
| Fold checkpoints | fold_0–fold_4, **each 239.46 MB** | Verified |
| Total checkpoint size | ~1.20 GB | Verified |
| Checkpoint weights loaded | ❌ NOT TESTED | Requires torch; use `verify_checkpoint_and_input.py` |
| Training provenance (was it trained on MAMA-MIA?) | ⚠️ UNCONFIRMED | numTraining=6941 is consistent with MAMA-MIA's ~1500 cases × 4-5 channels but not conclusive |

---

## 8. Critical Unresolved: Channel Mapping for Inference

The model expects exactly **1 input channel** labelled `"T1"`.  
MAMA-MIA provides up to **5 channels** per case (`_0000`–`_0004`).

**The specific channel to feed as model input has NOT been established by evidence.**

Candidates (based on model name "DCE MRI segmentation"):
- `_0001` (early post-contrast) — most likely if model targets enhancement
- `_0002` (peak post-contrast) — typical "T1 post-contrast" convention

**This MUST be verified before running inference.**

Verification sources to check:
1. `patient_info_files\` contents — may contain sequence labels
2. MAMA-MIA paper / Synapse dataset description page
3. `nnUNet_pretrained_weights` zip contents if extracted

---

## 9. Audit Summary Table

| Check | Status | Notes |
|---|---|---|
| Download process exited | ✅ PASS | Python process not running at check time |
| Total disk footprint | ✅ 87.81 GB | Measured |
| No active temp files | ✅ PASS | Measured |
| Top-level folder structure | ✅ PASS | 4 expected folders present |
| Image case count (approx) | ⚠️ WARNING | 1,445–1,506 case dirs; 61 may be empty |
| Image NIfTI file count | ✅ 7,601 verified | From audit log |
| Cases with all 5 channels | ⚠️ WARNING | 1,074/1,445 (74.2%); `_0004` most often missing |
| Gzip file integrity (sample) | ✅ PASS (21/21) | Not a full integrity check |
| NIfTI header validity (sample) | ✅ PASS (6 cases) | Shape, spacing, orientation valid |
| Expert segmentation masks exist | ✅ PASS (folder present) | Count not verified |
| Automatic segmentation masks exist | ✅ PASS (folder present) | Count not verified |
| Mask-to-case correspondence | ⚠️ NOT TESTED | |
| Patient info files present | ✅ PASS (folder present) | Contents not inspected |
| Channel-to-sequence mapping | ❌ NOT ESTABLISHED | Critical blocker for inference |
| Pretrained weights (downloaded) | ⚠️ WARNING | Zip cache only — not extracted |
| Local checkpoint (extracted) | ✅ PASS | 5 folds × 239 MB present |
| Checkpoint weight validity | ⚠️ NOT TESTED | Requires torch load |
| Model input compatibility | ❌ UNCONFIRMED | Channel selection not established |
| Inference ready | ❌ NOT YET | Channel mapping must be confirmed first |

---

## 10. Commands to Run Manually

Run these in a second terminal (read-only, no modifications):

```powershell
# A. Count expert masks
(Get-ChildItem -Path "E:\Medagentx\data\raw\MAMA-MIA\segmentations\expert" -Recurse -Filter "*.nii.gz" -ErrorAction SilentlyContinue).Count

# B. Count automatic masks
(Get-ChildItem -Path "E:\Medagentx\data\raw\MAMA-MIA\segmentations\automatic" -Recurse -Filter "*.nii.gz" -ErrorAction SilentlyContinue).Count

# C. List first 5 expert mask filenames
Get-ChildItem -Path "E:\Medagentx\data\raw\MAMA-MIA\segmentations\expert" -Recurse -Filter "*.nii.gz" | Select-Object -First 5 Name

# D. Check patient_info_files folder contents
Get-ChildItem -Path "E:\Medagentx\data\raw\MAMA-MIA\patient_info_files" -ErrorAction SilentlyContinue | Select-Object Name, Length

# E. Check if DUKE_001 has an expert mask
Get-ChildItem -Path "E:\Medagentx\data\raw\MAMA-MIA\segmentations" -Recurse -Filter "*DUKE_001*" -ErrorAction SilentlyContinue | Select-Object FullName
```

Expected output:
- Commands A–B: integer counts (likely ~1,445 or fewer for expert masks)
- Command C: filenames following a pattern like `DUKE_001.nii.gz` or `DUKE_001_seg.nii.gz`
- Command D: likely `.csv` or `.xlsx` files with patient metadata
- Command E: full path to the expert mask for DUKE_001

Paste the output and I will establish the mask naming convention and decide the inference case.
