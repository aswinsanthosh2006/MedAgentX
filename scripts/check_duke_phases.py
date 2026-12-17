import sys
from pathlib import Path
import numpy as np
import nibabel as nib

def analyze_case_phases(case_id: str):
    root = Path(__file__).resolve().parent.parent
    img_dir = root / "data" / "raw" / "MAMA-MIA" / "images" / case_id
    gt_path = root / "data" / "raw" / "MAMA-MIA" / "segmentations" / "expert" / f"{case_id}.nii.gz"

    if not gt_path.exists():
        print(f"Ground truth not found for {case_id}: {gt_path}")
        return

    gt_data = nib.load(gt_path).get_fdata().astype(np.uint8)
    tumor_voxels_count = np.sum(gt_data > 0)
    print(f"\n==================================================")
    print(f"Phase Analysis for {case_id} (Tumor voxels: {tumor_voxels_count})")
    print(f"==================================================")

    for nifti_file in sorted(img_dir.glob(f"{case_id}_*.nii.gz")):
        img_data = nib.load(nifti_file).get_fdata().astype(np.float32)
        tumor_vals = img_data[gt_data > 0]
        bg_vals = img_data[gt_data == 0]
        fg_bg_ratio = np.mean(tumor_vals) / (np.mean(bg_vals) + 1e-6)
        print(f"{nifti_file.name}:")
        print(f"  Overall: min={img_data.min():.1f}, max={img_data.max():.1f}, mean={img_data.mean():.2f}")
        print(f"  Tumor:   mean={tumor_vals.mean():.2f}, median={np.median(tumor_vals):.2f}, max={tumor_vals.max():.2f}")
        print(f"  Tumor / Background Mean Ratio: {fg_bg_ratio:.3f}")

if __name__ == "__main__":
    analyze_case_phases("DUKE_001")
    analyze_case_phases("DUKE_002")
