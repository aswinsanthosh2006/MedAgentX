from pathlib import Path
import json
import time

import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing.normalizer import Normalizer
from src.preprocessing.quality_checker import QualityChecker

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "raw" / "synthetic" / "synthetic_mri.nii.gz"
OUT = ROOT / "outputs" / "preprocessing_demo"
OUT.mkdir(parents=True, exist_ok=True)

def stats(data, mask):
    values = data[mask]
    if values.size == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }

def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Synthetic MRI not found: {INPUT}")

    start = time.perf_counter()
    print("[1/5] Loading synthetic MRI...")
    img = nib.load(str(INPUT))
    data = img.get_fdata(dtype=np.float32)
    spacing = tuple(float(v) for v in img.header.get_zooms()[:3])

    print("Shape:", data.shape)
    print("Spacing:", spacing)
    print("Affine:\n", img.affine)

    print("\n[2/5] Running quality assessment...")
    qa = QualityChecker.check_volume(data, spacing, str(INPUT))
    print(json.dumps(qa, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    if qa["status"] != "PASS":
        raise RuntimeError("Input failed quality assessment; normalization stopped.")

    foreground = data > 0
    before = stats(data, foreground)

    print("\n[3/5] Applying foreground Z-score normalization...")
    normalized = Normalizer.normalize(data, apply_zscore=True)
    after_mask = normalized > 0
    after = stats(normalized, after_mask)

    # Use the original foreground mask to compare the same voxels before/after.
    after_same_foreground = stats(normalized, foreground)

    output_nifti = OUT / "synthetic_mri_normalized.nii.gz"
    out_img = nib.Nifti1Image(normalized.astype(np.float32), img.affine, img.header.copy())
    out_img.set_data_dtype(np.float32)
    nib.save(out_img, str(output_nifti))

    reloaded = nib.load(str(output_nifti))
    affine_preserved = bool(np.allclose(img.affine, reloaded.affine, atol=1e-5))
    shape_preserved = bool(data.shape == reloaded.shape)

    print("Before:", before)
    print("After (same original foreground):", after_same_foreground)
    print("Shape preserved:", shape_preserved)
    print("Affine preserved:", affine_preserved)

    print("\n[4/5] Saving before-and-after visualization...")
    # Show the central slice using shared intensity limits for the original MRI.
    z = data.shape[2] // 2
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(data[:, :, z], cmap="gray", origin="lower")
    axes[0].set_title("Original synthetic MRI")
    axes[1].imshow(normalized[:, :, z], cmap="gray", origin="lower")
    axes[1].set_title("Foreground Z-score normalized")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    figure_path = OUT / "preprocessing_before_after.png"
    fig.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("\n[5/5] Writing preprocessing report...")
    report = {
        "case_id": "synthetic_preprocessing_demo",
        "input": str(INPUT),
        "normalized_output": str(output_nifti),
        "shape": list(data.shape),
        "spacing_mm": list(spacing),
        "qa": qa,
        "normalization": "Foreground Z-score; foreground defined as input intensity > 0",
        "statistics_before": before,
        "statistics_after_same_original_foreground": after_same_foreground,
        "shape_preserved": shape_preserved,
        "affine_preserved": affine_preserved,
        "duration_seconds": round(time.perf_counter() - start, 3),
        "clinical_note": "Synthetic software validation only; not clinical performance evidence."
    }

    report_path = OUT / "preprocessing_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)),
        encoding="utf-8"
    )

    print("\nSUCCESS: Preprocessing demonstration completed.")
    print("Normalized volume:", output_nifti)
    print("Before/after figure:", figure_path)
    print("Report:", report_path)

if __name__ == "__main__":
    main()

