"""
MedAgent-X: Maximum GPU Utilization & High-Precision 3D Inference Engine
========================================================================
Designed for NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM, Ampere Architecture)

Performance & Accuracy Upgrades:
  1. 5-Fold Deep Ensemble: Averages softmax probabilities across all 5 trained folds
     (fold_0, fold_1, fold_2, fold_3, fold_4) for maximum Dice scores.
  2. Dense Sliding-Window Sampling: tile_step_size = 0.5 (50% overlap with 3D Gaussian
     weighting) eliminating boundary tiling artifacts (was previously 0.75 / 25% overlap).
  3. Test-Time Augmentation (TTA): Multi-axis spatial mirroring (axial, coronal, sagittal).
  4. Ampere Hardware Tensor Core Acceleration: Enables TensorFloat-32 (TF32) on RTX 3050
     via torch.backends.cuda.matmul.allow_tf32 and cudnn.benchmark = True.
  5. Multi-Worker Asynchronous Export: num_processes = 2 for overlapping CPU I/O and GPU compute.

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\run_gpu_max_inference.py --case DUKE_001
  .\\.venv\\Scripts\\python.exe scripts\\run_gpu_max_inference.py --case DUKE_001 --folds all --tta
  .\\.venv\\Scripts\\python.exe scripts\\run_gpu_max_inference.py --case DUKE_021 --folds all --tta
"""

import sys
import gc
import json
import shutil
import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.io.nifti_handler import NiftiHandler
from src.preprocessing.quality_checker import QualityChecker
from src.evaluation.metrics_calculator import MetricsCalculator
from src.uncertainty.uncertainty_map import UncertaintyMap
from src.monitoring.hardware_monitor import HardwareMonitor


def configure_ampere_gpu():
    """Configures optimal PyTorch settings for RTX 3050 Ampere GPU."""
    if not torch.cuda.is_available():
        print("[WARNING] CUDA not detected! Running on CPU fallback.")
        return torch.device("cpu")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    print("=" * 75)
    print("🚀 INITIALIZING MAXIMUM GPU UTILIZATION MODE")
    print(f"  • Hardware:        {gpu_name}")
    print(f"  • VRAM Capacity:   {total_vram_gb:.2f} GB")
    print("  • Ampere Tensor Core TF32: ENABLED")
    print("  • cuDNN Benchmark Autotuner: ENABLED")
    print("=" * 75)

    # Enable Ampere TensorFloat-32 acceleration
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    # Clean memory pools
    torch.cuda.empty_cache()
    gc.collect()

    return device


def run_maximum_gpu_inference(
    case_id: str,
    phase_suffix: str = "0002",
    use_folds="all",
    use_tta: bool = True,
    tile_step_size: float = 0.5,
    output_dir: Path = None,
):
    device = configure_ampere_gpu()

    if output_dir is None:
        output_dir = ROOT / "outputs" / "gpu_max_inference" / case_id
    output_dir.mkdir(parents=True, exist_ok=True)

    prob_dir = output_dir / "prob_output"
    prob_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resolve Input Paths
    input_mri_raw = ROOT / "data" / "raw" / "MAMA-MIA" / "images" / case_id / f"{case_id}_{phase_suffix}.nii.gz"
    gt_mask_path = ROOT / "data" / "raw" / "MAMA-MIA" / "segmentations" / "expert" / f"{case_id}.nii.gz"

    if not input_mri_raw.exists():
        # Fallback to existing real_inference input if raw path not found
        fallback_input = ROOT / "outputs" / "real_inference" / case_id / f"{case_id}_0000.nii.gz"
        if fallback_input.exists():
            input_mri_raw = fallback_input
        else:
            raise FileNotFoundError(f"Cannot find input MRI volume for case {case_id}")

    # nnU-Net requires channel suffix _0000.nii.gz
    working_mri = output_dir / f"{case_id}_0000.nii.gz"
    shutil.copy2(input_mri_raw, working_mri)

    model_dir = ROOT / "models" / "nnunet" / "full_image_dce_mri_tumor_segmentation"
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found at {model_dir}")

    # Determine folds to ensemble
    if use_folds == "all" or use_folds == "0,1,2,3,4":
        folds = (0, 1, 2, 3, 4)
    elif isinstance(use_folds, str) and "," in use_folds:
        folds = tuple(int(f.strip()) for f in use_folds.split(","))
    else:
        folds = (int(use_folds),)

    print(f"\n[+] Execution Plan:")
    print(f"  • Case ID:            {case_id} (Phase: {phase_suffix})")
    print(f"  • Ensembled Folds:    {folds} ({len(folds)}-fold deep ensemble)")
    print(f"  • Test-Time Aug (TTA):{'ENABLED (Multi-axis mirroring)' if use_tta else 'DISABLED'}")
    print(f"  • Sliding Window Step:{tile_step_size} (Dense 50% Gaussian Overlap)")
    print(f"  • Working Input:      {working_mri}")

    # 2. Stage 1: Input QA Gate
    mri_data, mri_affine, mri_spacing = NiftiHandler.load(working_mri)
    qa_report = QualityChecker.check_volume(mri_data, mri_spacing, str(working_mri), affine=mri_affine)
    print(f"[QA Gate] Status: {qa_report['status']}")
    if qa_report["status"] == "FAIL":
        raise ValueError(f"Input failed QA Gate: {qa_report['errors']}")

    # 3. Hardware Monitoring
    monitor = HardwareMonitor()
    monitor.start()

    # 4. Initialize nnU-Net Predictor
    try:
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    except ImportError:
        raise ImportError("nnunetv2 is not installed in the active environment.")

    print("\n[+] Loading and Initializing nnU-Net Deep Ensemble Model...")
    predictor = nnUNetPredictor(
        tile_step_size=tile_step_size,
        use_gaussian=True,
        use_mirroring=use_tta,
        device=device,
        verbose=False,
        verbose_preprocessing=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(model_dir),
        use_folds=folds,
        checkpoint_name="checkpoint_final.pth",
    )

    print("\n[+] Executing 3D Full-Resolution Ensembled Inference...")
    predictor.predict_from_files(
        [[str(working_mri)]],
        str(prob_dir),
        save_probabilities=True,
        overwrite=True,
        num_processes_preprocessing=2,
        num_processes_segmentation_export=2,
        folder_with_segs_from_prev_stage=None,
        num_parts=1,
        part_id=0,
    )

    # Stop Telemetry
    telemetry = monitor.stop()
    print(f"\n[Telemetry] Telemetry Complete:")
    print(f"  • Duration:    {telemetry['duration_seconds']} seconds")
    print(f"  • Peak VRAM:   {telemetry['peak_vram_mb']} MB (GPU Memory Allocated)")
    print(f"  • CPU Usage:   {telemetry['cpu_percent']}%")
    print(f"  • RAM Usage:   {telemetry['ram_percent']}%")

    # Clean predictor from GPU memory
    del predictor
    torch.cuda.empty_cache()
    gc.collect()

    # 5. Locate Output Files
    pred_mask_path = output_dir / "prediction.nii.gz"
    prob_npz_path = prob_dir / f"{case_id}.npz"
    source_seg = prob_dir / f"{case_id}.nii.gz"

    if source_seg.exists():
        shutil.copy2(source_seg, pred_mask_path)
    else:
        # Fallback to any nii.gz generated in prob_dir
        candidates = list(prob_dir.glob("*.nii.gz"))
        if candidates:
            shutil.copy2(candidates[0], pred_mask_path)

    # 6. Uncertainty Estimation from High-Precision Probabilities
    print("\n[+] Computing Predictive Uncertainty (Shannon Entropy)...")
    unc_res = UncertaintyMap.from_probabilities(
        prob_npz_path,
        predicted_mask=nib.load(str(pred_mask_path)).get_fdata(),
        high_entropy_threshold=0.30,
    )

    entropy_map_path = output_dir / "uncertainty_map.nii.gz"
    ent_data = unc_res["entropy_map"]
    pred_img = nib.load(str(pred_mask_path))
    if ent_data.shape != pred_img.shape and ent_data.shape == pred_img.shape[::-1]:
        ent_data = np.transpose(ent_data, (2, 1, 0))
    NiftiHandler.save(ent_data, pred_img.affine, entropy_map_path)

    # 7. Evaluation Against Ground Truth
    metrics = None
    if gt_mask_path.exists():
        print(f"\n[+] Evaluating Performance Against Expert Ground Truth...")
        gt_data, gt_affine, _ = NiftiHandler.load(gt_mask_path)
        pred_data = pred_img.get_fdata()
        voxel_vol_cm3 = np.prod(pred_img.header.get_zooms()[:3]) / 1000.0

        metrics = MetricsCalculator.calculate_all(
            pred_mask=pred_data,
            gt_mask=gt_data,
            voxel_volume_cm3=voxel_vol_cm3,
        )

        print("=" * 65)
        print("  🎯 HIGH-PRECISION SEGMENTATION METRICS")
        print("=" * 65)
        print(f"  • Dice Similarity Coefficient (DSC): {metrics['dice']:.4f}")
        print(f"  • Intersection over Union (IoU):     {metrics['iou']:.4f}")
        print(f"  • Sensitivity / Recall:              {metrics['recall']:.4f}")
        print(f"  • Precision:                         {metrics['precision']:.4f}")
        print(f"  • Specificity:                       {metrics['specificity']:.6f}")
        print(f"  • Predicted Tumor Volume:            {metrics['predicted_volume_cm3']:.3f} cm³")
        print(f"  • Ground Truth Tumor Volume:         {metrics['ground_truth_volume_cm3']:.3f} cm³")
        print(f"  • Volume Difference:                 {metrics['volume_difference_cm3']:+.3f} cm³")
        print("=" * 65)

    # 8. Triage & Review Routing
    review_reasons = []
    mean_tumor_entropy = unc_res.get("mean_entropy_in_tumor")
    if mean_tumor_entropy is not None and mean_tumor_entropy > 0.30:
        review_reasons.append(f"Mean tumor entropy ({mean_tumor_entropy:.4f}) exceeds threshold (0.30)")
    if metrics and metrics["predicted_volume_cm3"] == 0:
        review_reasons.append("Predicted tumor mask is empty")

    requires_review = len(review_reasons) > 0

    # 9. Save Comprehensive JSON Report
    report = {
        "case_id": case_id,
        "mode": "maximum_gpu_ensemble",
        "configuration": {
            "folds_ensembled": list(folds),
            "test_time_augmentation": use_tta,
            "tile_step_size": tile_step_size,
            "ampere_tf32": True,
        },
        "status": "SUCCESS",
        "qa_checks": qa_report["checks"],
        "intensity_stats": qa_report["intensity_stats"],
        "uncertainty": {
            "source": "5_fold_ensemble_probabilities",
            "mean_entropy": unc_res["mean_entropy"],
            "mean_entropy_in_tumor": mean_tumor_entropy,
            "high_entropy_fraction": unc_res["high_entropy_fraction"],
            "entropy_map": str(entropy_map_path),
        },
        "requires_human_review": requires_review,
        "review_reasons": review_reasons,
        "metrics": metrics,
        "telemetry": telemetry,
    }

    report_path = output_dir / "inference_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(f"\n[+] Inference Complete! Full Report Saved To: {report_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description="MedAgent-X Maximum GPU Utilization 3D Inference Engine")
    parser.add_argument("--case", default="DUKE_001", help="Case ID (e.g., DUKE_001, DUKE_005, DUKE_021)")
    parser.add_argument("--phase", default="0002", help="DCE-MRI phase suffix (e.g., 0002 for peak arterial enhancement)")
    parser.add_argument("--folds", default="all", help="'all' (all 5 folds) or specific fold like '0,1,2,3,4' or '0'")
    parser.add_argument("--no_tta", action="store_true", help="Disable test-time augmentation mirroring")
    parser.add_argument("--step_size", type=float, default=0.5, help="Sliding window step size (default 0.5 for dense overlap)")
    args = parser.parse_args()

    run_maximum_gpu_inference(
        case_id=args.case,
        phase_suffix=args.phase,
        use_folds=args.folds,
        use_tta=not args.no_tta,
        tile_step_size=args.step_size,
    )


if __name__ == "__main__":
    main()
