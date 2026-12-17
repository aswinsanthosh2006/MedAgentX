import sys
import json
import csv
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.ndimage import binary_erosion, binary_dilation, shift

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.io.nifti_handler import NiftiHandler
from src.evaluation.metrics_calculator import MetricsCalculator
from src.visualization.mri_3d_comparison import MRI3DComparisonVisualizer

def generate_scenarios(gt_mask: np.ndarray):
    scenarios = {}
    
    # 1. Baseline prediction (Perfect)
    scenarios["1_baseline"] = gt_mask.copy()
    
    # 2. Under-segmentation (Eroded)
    scenarios["2_under_segmentation"] = binary_erosion(gt_mask, iterations=2).astype(np.uint8)
    
    # 3. Over-segmentation (Dilated)
    scenarios["3_over_segmentation"] = binary_dilation(gt_mask, iterations=2).astype(np.uint8)
    
    # 4. Mislocalized tumor (Shifted)
    scenarios["4_mislocalized"] = shift(gt_mask, shift=(0, 20, 0), order=0).astype(np.uint8)
    
    # 5. False-positive blobs
    fp_mask = gt_mask.copy()
    fp_mask[40:50, 40:50, 40:50] = 1
    fp_mask[100:110, 100:110, 20:30] = 1
    scenarios["5_false_positives"] = fp_mask
    
    # 6. Noisy boundary
    noisy = gt_mask.copy()
    noise = np.random.random(gt_mask.shape) > 0.8
    edge = binary_dilation(gt_mask) ^ binary_erosion(gt_mask)
    noisy[edge & noise] = 1
    noisy[edge & ~noise] = 0
    scenarios["6_noisy_boundary"] = noisy
    
    # 7. Partial segmentation (Cut in half)
    partial = gt_mask.copy()
    z, y, x = np.where(gt_mask > 0)
    if len(z) > 0:
        mid_y = int(np.median(y))
        partial[:, mid_y:, :] = 0
    scenarios["7_partial_segmentation"] = partial
    
    # 8. Complete miss
    scenarios["8_complete_miss"] = np.zeros_like(gt_mask)
    
    return scenarios

def main():
    mri_path = ROOT / "data" / "raw" / "synthetic" / "synthetic_mri.nii.gz"
    gt_path = ROOT / "data" / "raw" / "synthetic" / "synthetic_gt.nii.gz"
    out_dir = ROOT / "outputs" / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading MRI and Ground Truth from {mri_path.parent}...")
    mri_data, mri_affine, mri_spacing = NiftiHandler.load(mri_path)
    gt_data, gt_affine, _ = NiftiHandler.load(gt_path)
    
    voxel_vol_cm3 = float(np.prod(mri_spacing)) / 1000.0
    
    scenarios = generate_scenarios(gt_data)
    
    all_metrics = []
    
    for name, pred_mask in scenarios.items():
        print(f"\nProcessing scenario: {name}")
        scenario_dir = out_dir / name
        scenario_dir.mkdir(exist_ok=True)
        
        # Save NIfTI prediction
        pred_path = scenario_dir / f"{name}_prediction.nii.gz"
        NiftiHandler.save(pred_mask, mri_affine, pred_path)
        
        # Calculate metrics
        metrics = MetricsCalculator.calculate_all(pred_mask, gt_data, voxel_vol_cm3)
        metrics["scenario"] = name
        all_metrics.append(metrics)
        
        # Generate tri-planar visualization
        print(f"Generating visualization for {name}...")
        MRI3DComparisonVisualizer.plot_orthogonal(mri_data, pred_mask, str(scenario_dir / f"{name}_visualization.png"))
        
    # Save CSV metrics
    csv_path = out_dir / "scenario_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_metrics[0].keys())
        writer.writeheader()
        writer.writerows(all_metrics)
        
    # Save JSON metrics
    json_path = out_dir / "scenario_metrics.json"
    with open(json_path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
        
    # Save Markdown report
    md_path = out_dir / "scenario_comparison_report.md"
    with open(md_path, "w") as f:
        f.write("# Synthetic Failure Scenarios Comparison Report\n\n")
        f.write("| Scenario | Dice | IoU | Precision | Recall | Specificity | Pred Vol (cm³) | Vol Diff (cm³) |\n")
        f.write("|----------|------|-----|-----------|--------|-------------|----------------|----------------|\n")
        for m in all_metrics:
            f.write(f"| {m['scenario']} | {m['dice']:.4f} | {m['iou']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['specificity']:.4f} | {m['predicted_volume_cm3']:.2f} | {m['volume_difference_cm3']:.2f} |\n")
            
    print(f"\nSUCCESS: All scenarios generated and evaluated. Results saved to {out_dir}")

if __name__ == "__main__":
    main()
