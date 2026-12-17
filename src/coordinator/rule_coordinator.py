"""
Rule-based adaptive coordinator for MedAgent-X.

Orchestrates: QA → Resource check → Segmentation →
              Uncertainty estimation → Reliability routing →
              Evaluation → Visualization → Report.

Supports:
  mode='real'      — nnU-Net inference with optional probability export.
  mode='synthetic' — threshold segmenter, no torch/GPU required.
"""

import os
from pathlib import Path
import json
import numpy as np

from src.io.nifti_handler import NiftiHandler
from src.preprocessing.quality_checker import QualityChecker
from src.evaluation.metrics_calculator import MetricsCalculator
from src.explainability.slice_overlay import SliceOverlayVisualizer

# NnUnetSegmenter and HardwareMonitor are imported lazily inside
# process_case() to avoid triggering torch/nnunetv2 in synthetic mode.

# ── Uncertainty routing thresholds ────────────────────────────────────────────
# These are initial, un-calibrated thresholds chosen conservatively.
# They MUST be validated against a held-out set before use in any formal
# evaluation. Do not report predictions based on these thresholds as
# clinically validated.
_UNCERTAINTY_REVIEW_THRESHOLD = 0.30   # mean_entropy; above → flag for review
_HIGH_ENTROPY_FRACTION_LIMIT  = 0.15   # fraction of high-entropy voxels; above → flag


class RuleCoordinator:
    """
    Rule-based adaptive coordinator for MedAgent-X.

    process_case() returns a result dict whose 'status' is one of:
        'SUCCESS'          — prediction produced and saved.
        'QA_FAILED'        — input rejected at the QA gate.
        'INFERENCE_FAILED' — segmentation raised an exception.
        'SKIPPED'          — explicitly skipped (reserved for future use).
    """

    def __init__(self, model_dir=None, mode: str = "real",
                 save_probabilities: bool = False,
                 fold: int | str = 0,
                 tile_step_size: float = 0.75,
                 use_tta: bool = False):
        """
        Args:
            model_dir:          Path to the nnU-Net checkpoint folder.
                                Required when mode='real'.
            mode:               'real' or 'synthetic'.
            save_probabilities: When True and mode='real', invoke
                                run_with_probabilities() so that softmax
                                outputs are available for entropy estimation.
                                Adds ~600 MB per case to disk.
            fold:               Fold index (0-4) or 'all' for 5-fold ensemble.
            tile_step_size:     Sliding-window step size (default 0.75).
            use_tta:            Enable test-time mirroring augmentation.
        """
        self.model_dir = model_dir
        self.mode = mode
        self.save_probabilities = save_probabilities
        self.fold = fold
        self.tile_step_size = tile_step_size
        self.use_tta = use_tta

    def process_case(
        self,
        input_mri: str,
        output_pred: str,
        gt_mask: str = None,
        fallback_to_cpu: bool = False,
    ) -> dict:
        """
        Runs the full pipeline for one case.

        Returns:
            dict with fields:
                case_id, mode, input_mri, output_pred, gt_mask,
                status, qa_report, uncertainty_summary,
                requires_human_review, review_reasons,
                metrics, telemetry, viz_path, errors, warnings.
        """
        in_name = Path(input_mri).name
        case_id = in_name[:-7] if in_name.endswith(".nii.gz") else Path(input_mri).stem
        print(f"=== RuleCoordinator: Processing {case_id} (mode={self.mode}) ===")

        result = {
            "case_id":               case_id,
            "mode":                  self.mode,
            "input_mri":             str(input_mri),
            "output_pred":           str(output_pred),
            "gt_mask":               str(gt_mask) if gt_mask else None,
            "status":                "UNKNOWN",
            "qa_report":             None,
            "uncertainty_summary":   None,
            "requires_human_review": False,
            "review_reasons":        [],
            "metrics":               None,
            "telemetry":             None,
            "viz_path":              None,
            "errors":                [],
            "warnings":              [],
        }

        # ── Stage 1: Load ─────────────────────────────────────────────────────
        try:
            data, affine, spacing = NiftiHandler.load(input_mri)
        except FileNotFoundError as exc:
            result["status"] = "QA_FAILED"
            result["errors"].append(f"Input file not found: {exc}")
            print(f"[ERROR] {exc}")
            return result

        # ── Stage 2: QA gate ──────────────────────────────────────────────────
        qa_report = QualityChecker.check_volume(
            data, spacing, str(input_mri), affine=affine
        )
        result["qa_report"] = qa_report

        if qa_report["status"] == "FAIL":
            result["status"] = "QA_FAILED"
            print(f"[QA FAILED] {qa_report['errors']}")
            return result

        if qa_report.get("warnings"):
            result["warnings"].extend(qa_report["warnings"])
            print(f"[QA WARNING] {qa_report['warnings']}")

        # ── Stage 3: Segmentation ─────────────────────────────────────────────
        telemetry = {
            "duration_seconds": None,
            "cpu_percent":      None,
            "ram_percent":      None,
            "peak_vram_mb":     "N/A",
        }
        try:
            from src.monitoring.hardware_monitor import HardwareMonitor
            monitor = HardwareMonitor()
            monitor.start()
        except Exception as exc:
            result["warnings"].append(f"HardwareMonitor unavailable: {exc}")
            monitor = None

        probabilities_path = None   # will remain None in synthetic mode

        try:
            if self.mode == "real":
                from src.models.nnunet_wrapper import NnUnetSegmenter
                segmenter = NnUnetSegmenter(
                    model_dir=self.model_dir,
                    fold=self.fold,
                    tile_step_size=self.tile_step_size,
                    use_tta=self.use_tta,
                )
                if self.save_probabilities:
                    # Write outputs to a directory; nnU-Net names files by case ID
                    prob_output_dir = Path(output_pred).parent / "prob_output"
                    inference_result = segmenter.run_with_probabilities(
                        input_mri, prob_output_dir, fallback_to_cpu
                    )
                    # Copy labelmap to the caller-specified output_pred path
                    import shutil
                    src_lm = inference_result["labelmap_path"]
                    if src_lm.exists():
                        shutil.copy2(src_lm, output_pred)
                    probabilities_path = inference_result["probabilities_path"]
                else:
                    segmenter.run(input_mri, output_pred, fallback_to_cpu)

            elif self.mode == "synthetic":
                from src.models.synthetic_segmenter import SyntheticSegmenter
                segmenter = SyntheticSegmenter()
                segmenter.run(input_mri, output_pred)
            else:
                raise ValueError(f"Unknown mode: {self.mode!r}")

        except Exception as exc:
            result["status"] = "INFERENCE_FAILED"
            result["errors"].append(f"Inference failed: {exc}")
            print(f"[ERROR] Inference failed: {exc}")
            if monitor:
                telemetry = monitor.stop()
            result["telemetry"] = telemetry
            return result

        if monitor:
            telemetry = monitor.stop()
        result["telemetry"] = telemetry
        print(f"[Telemetry] {telemetry}")

        # ── Stage 4: Load prediction ──────────────────────────────────────────
        try:
            pred_data, pred_affine, pred_spacing = NiftiHandler.load(output_pred)
        except Exception as exc:
            result["status"] = "INFERENCE_FAILED"
            result["errors"].append(f"Could not load prediction: {exc}")
            return result

        # ── Stage 4.5: Uncertainty estimation ─────────────────────────────────
        uncertainty_summary = None

        if probabilities_path is not None and Path(probabilities_path).exists():
            try:
                from src.uncertainty.uncertainty_map import UncertaintyMap
                unc = UncertaintyMap.from_probabilities(
                    probabilities_path,
                    predicted_mask=pred_data,
                    high_entropy_threshold=_UNCERTAINTY_REVIEW_THRESHOLD,
                )
                uncertainty_summary = {
                    "source":                  unc["source"],
                    "mean_entropy":            float(unc["mean_entropy"]),
                    "mean_entropy_in_tumor":   (
                        float(unc["mean_entropy_in_tumor"])
                        if unc["mean_entropy_in_tumor"] is not None else None
                    ),
                    "high_entropy_fraction":   float(unc["high_entropy_fraction"]),
                    "threshold_used":          unc["threshold_used"],
                    "threshold_provenance":    "initial_uncalibrated",
                    "warnings":                unc["warnings"],
                }

                # Save entropy map as NIfTI for visualisation / reporting
                try:
                    entropy_path = Path(output_pred).parent / "uncertainty_map.nii.gz"
                    ent_data = unc["entropy_map"]
                    if ent_data.shape != pred_data.shape and ent_data.shape == pred_data.shape[::-1]:
                        ent_data = np.transpose(ent_data, (2, 1, 0))
                    NiftiHandler.save(
                        ent_data, pred_affine, entropy_path
                    )
                    uncertainty_summary["entropy_map_path"] = str(entropy_path)
                    print(f"[Uncertainty] Saved entropy map to {entropy_path}")
                except Exception as save_exc:
                    result["warnings"].append(
                        f"Could not save uncertainty map NIfTI: {save_exc}"
                    )

                print(
                    f"[Uncertainty] mean_entropy={uncertainty_summary['mean_entropy']:.4f}, "
                    f"in_tumor={uncertainty_summary['mean_entropy_in_tumor']}, "
                    f"high_frac={uncertainty_summary['high_entropy_fraction']:.4f}"
                )

            except Exception as exc:
                result["warnings"].append(
                    f"Uncertainty estimation failed: {exc}"
                )
                uncertainty_summary = {
                    "source":   "failed",
                    "error":    str(exc),
                    "warnings": [],
                }
        elif self.mode == "real" and self.save_probabilities:
            # Probabilities were requested but the file was not found
            result["warnings"].append(
                "Probability file expected but not found; "
                "uncertainty estimation skipped."
            )
            uncertainty_summary = {
                "source":   "unavailable",
                "warnings": ["Probability .npz was not produced."],
            }

        result["uncertainty_summary"] = uncertainty_summary

        # ── Stage 4.6: Reliability / review routing ────────────────────────────
        review_reasons = []

        if uncertainty_summary is not None:
            src = uncertainty_summary.get("source", "")
            if src == "probabilities":
                me = uncertainty_summary.get("mean_entropy", 0.0)
                me_tumor = uncertainty_summary.get("mean_entropy_in_tumor")
                hf = uncertainty_summary.get("high_entropy_fraction", 0.0)
                if me > _UNCERTAINTY_REVIEW_THRESHOLD:
                    review_reasons.append(
                        f"mean_entropy {me:.4f} exceeds threshold "
                        f"{_UNCERTAINTY_REVIEW_THRESHOLD} (uncalibrated)"
                    )
                if me_tumor is not None and me_tumor > _UNCERTAINTY_REVIEW_THRESHOLD:
                    review_reasons.append(
                        f"mean_entropy_in_tumor {me_tumor:.4f} exceeds threshold "
                        f"{_UNCERTAINTY_REVIEW_THRESHOLD} (uncalibrated)"
                    )
                if hf > _HIGH_ENTROPY_FRACTION_LIMIT:
                    review_reasons.append(
                        f"high_entropy_fraction {hf:.4f} exceeds limit "
                        f"{_HIGH_ENTROPY_FRACTION_LIMIT} (uncalibrated)"
                    )
            elif src in ("failed", "unavailable"):
                review_reasons.append(
                    "Uncertainty could not be computed — routing to review "
                    "as a precaution."
                )

        # Prediction-level sanity check
        nonzero_pred = int((pred_data > 0).sum())
        if nonzero_pred == 0:
            review_reasons.append(
                "Predicted mask is empty — model produced no foreground voxels."
            )

        if review_reasons:
            result["requires_human_review"] = True
        result["review_reasons"] = review_reasons

        if result["requires_human_review"]:
            print(f"[Review] Case flagged for human review: {review_reasons}")
        else:
            print("[Review] Prediction accepted — no review flags raised.")

        # ── Stage 5: Evaluate against ground truth ─────────────────────────────
        gt_data = None
        metrics = None

        if gt_mask and Path(gt_mask).exists():
            try:
                gt_data, gt_affine, _ = NiftiHandler.load(gt_mask)
                if not np.allclose(gt_affine, pred_affine, atol=1e-4):
                    msg = (
                        "Spatial alignment mismatch between GT and prediction "
                        "— metrics skipped."
                    )
                    result["warnings"].append(msg)
                    print(f"[WARNING] {msg}")
                else:
                    voxel_vol = float(np.prod(spacing)) / 1000.0
                    metrics = MetricsCalculator.calculate_all(
                        pred_data, gt_data, voxel_volume_cm3=voxel_vol
                    )
                    print(
                        f"[Metrics] Dice={metrics['dice']:.4f}, "
                        f"IoU={metrics['iou']:.4f}"
                    )
            except Exception as exc:
                result["warnings"].append(f"Metrics calculation failed: {exc}")
                print(f"[WARNING] Metrics failed: {exc}")
        elif gt_mask:
            result["warnings"].append(
                f"GT mask specified but not found: {gt_mask}"
            )

        result["metrics"] = metrics

        # ── Stage 6: Visualize ─────────────────────────────────────────────────
        viz_path = str(
            Path(output_pred).parent.parent / "figures"
            / f"{case_id}_overlay.png"
        )
        try:
            Path(viz_path).parent.mkdir(parents=True, exist_ok=True)
            SliceOverlayVisualizer.generate_triplanar_figure(
                data, pred_data, gt_data, viz_path
            )
            result["viz_path"] = viz_path
            print(f"[Viz] Saved to {viz_path}")
        except Exception as exc:
            result["warnings"].append(f"Visualization failed: {exc}")
            print(f"[WARNING] Visualization failed: {exc}")

        result["status"] = "SUCCESS"
        print(f"=== RuleCoordinator: {case_id} — {result['status']} ===")
        return result
