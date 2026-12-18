from pathlib import Path
import sys
import time
import json
import traceback

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import nibabel as nib
import psutil

from tests.create_synthetic_mri import generate_synthetic_data
from src.models.synthetic_segmenter import SyntheticSegmenter
from src.evaluation.metrics_calculator import MetricsCalculator
from src.explainability.slice_overlay import SliceOverlayVisualizer
from src.reporting.report_generator import ReportGenerator
from src.preprocessing.quality_checker import QualityChecker

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw" / "synthetic"
PRED_DIR = ROOT / "data" / "predictions" / "synthetic"
FIG_DIR = ROOT / "outputs" / "figures"
REPORT_DIR = ROOT / "outputs" / "reports"
LOG_DIR = ROOT / "outputs" / "logs"

def main():
    for folder in (RAW_DIR, PRED_DIR, FIG_DIR, REPORT_DIR, LOG_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    log_path = LOG_DIR / "synthetic_pipeline.log"
    started = time.perf_counter()
    process = psutil.Process()
    ram_before = psutil.virtual_memory().percent

    try:
        print("[1/6] Generating deterministic synthetic MRI and ground truth...")
        generate_synthetic_data(RAW_DIR)

        mri_path = RAW_DIR / "synthetic_mri.nii.gz"
        gt_path = RAW_DIR / "synthetic_gt.nii.gz"
        pred_path = PRED_DIR / "synthetic_prediction.nii.gz"

        print("[2/6] Loading volumes and checking spatial metadata...")
        mri_img = nib.load(str(mri_path))
        gt_img = nib.load(str(gt_path))
        mri = mri_img.get_fdata(dtype=np.float32)
        gt = gt_img.get_fdata(dtype=np.float32)

        if mri.shape != gt.shape:
            raise ValueError(f"Shape mismatch: MRI {mri.shape}, GT {gt.shape}")
        if not np.allclose(mri_img.affine, gt_img.affine, atol=1e-4):
            raise ValueError("MRI and ground-truth affines do not match")

        qa = QualityChecker.check_volume(mri, tuple(mri_img.header.get_zooms()[:3]), str(mri_path))
        print("QA result:", qa)

        if qa.get("status") == "FAIL":
            raise RuntimeError(f"Synthetic MRI failed quality assessment: {qa.get('errors', [])}")

        print("[3/6] Running threshold-based synthetic baseline...")
        segmenter = SyntheticSegmenter(threshold=300.0, min_size=20)
        pred = segmenter.run(mri_path, pred_path)

        print("[4/6] Calculating metrics against ground truth...")
        voxel_volume_cm3 = float(np.prod(mri_img.header.get_zooms()[:3])) / 1000.0
        metrics = MetricsCalculator.calculate_all(pred, gt, voxel_volume_cm3)
        print(json.dumps(metrics, indent=2))

        print("[5/6] Creating tri-planar visualization...")
        viz_path = FIG_DIR / "synthetic_overlay.png"
        SliceOverlayVisualizer.generate_triplanar_figure(mri, pred, gt, str(viz_path))

        elapsed = time.perf_counter() - started
        telemetry = {
            "duration_seconds": round(elapsed, 3),
            "peak_vram_mb": None,
            "cpu_percent": psutil.cpu_percent(interval=0.2),
            "ram_percent": psutil.virtual_memory().percent,
            "process_rss_mb": round(process.memory_info().rss / (1024 * 1024), 2),
            "ram_percent_before": ram_before,
            "execution_device": "CPU",
            "note": "Synthetic threshold baseline; GPU/VRAM not used or measured."
        }

        qa_summary = {
            "status": qa.get("status", "PASS"),
            "shape": list(mri.shape),
            "spacing": list(mri_img.header.get_zooms()[:3]),
            "errors": qa.get("errors", [])
        }

        print("[6/6] Writing technical report...")
        ReportGenerator.generate(
            case_id="synthetic_baseline",
            metrics=metrics,
            telemetry=telemetry,
            qa_report=qa_summary,
            output_dir=REPORT_DIR
        )

        log_path.write_text(
            "MedAgent-X synthetic pipeline completed successfully.\n"
            f"Input: {mri_path}\nGround truth: {gt_path}\nPrediction: {pred_path}\n"
            f"Visualization: {viz_path}\nElapsed seconds: {elapsed:.3f}\n"
            f"Metrics: {json.dumps(metrics)}\n",
            encoding="utf-8"
        )

        print("\nSUCCESS: Synthetic pipeline completed.")
        print("Prediction:", pred_path)
        print("Visualization:", viz_path)
        print("Report:", REPORT_DIR / "synthetic_baseline_report.md")
        print("Log:", log_path)

    except Exception as exc:
        log_path.write_text(
            f"FAILED: {exc}\n\n{traceback.format_exc()}",
            encoding="utf-8"
        )
        print(f"\nPIPELINE FAILED: {exc}")
        print("Details:", log_path)
        raise

if __name__ == "__main__":
    main()
