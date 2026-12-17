#!/usr/bin/env python3
"""
CLI Pipeline Entrypoint for MedAgent-X
"""

import argparse
from pathlib import Path
from src.coordinator.rule_coordinator import RuleCoordinator
from src.reporting.report_generator import ReportGenerator

def main():
    parser = argparse.ArgumentParser(description="MedAgent-X: 3D Breast Tumor Segmentation Pipeline")
    parser.add_argument("--input", required=True, help="Path to input NIfTI image (or directory in batch mode)")
    parser.add_argument("--output", required=True, help="Path to output predicted mask NIfTI (or directory in batch mode)")
    parser.add_argument("--ground-truth", default=None, help="Path to ground truth expert mask (optional)")
    parser.add_argument("--mode", choices=["synthetic", "single-case", "batch"], default="single-case")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference fallback")
    
    args = parser.parse_args()
    
    workspace = Path(__file__).resolve().parent
    model_dir = workspace / "models" / "nnunet" / "full_image_dce_mri_tumor_segmentation"

    coord_mode = "synthetic" if args.mode == "synthetic" else "real"
    coordinator = RuleCoordinator(
        model_dir=model_dir if coord_mode == "real" else None,
        mode=coord_mode,
        save_probabilities=(coord_mode == "real"),
    )

    if args.mode == "batch":
        input_dir = Path(args.input)
        output_dir = Path(args.output)
        if not input_dir.is_dir():
            print(f"[ERROR] --mode batch requires --input to be a directory: {input_dir}")
            exit(1)
        output_dir.mkdir(parents=True, exist_ok=True)
        nifti_files = sorted(input_dir.glob("*.nii.gz"))
        if not nifti_files:
            print(f"[ERROR] No .nii.gz files found in {input_dir}")
            exit(1)
        failures = 0
        for nifti_file in nifti_files:
            stem = nifti_file.name[:-7] if nifti_file.name.endswith(".nii.gz") else nifti_file.stem
            out_pred = output_dir / f"{stem}_pred.nii.gz"
            result = coordinator.process_case(
                input_mri=str(nifti_file),
                output_pred=str(out_pred),
                gt_mask=None,
                fallback_to_cpu=args.cpu,
            )
            if result.get("status") != "SUCCESS":
                failures += 1
            else:
                ReportGenerator.generate(
                    case_id=result.get("case_id", stem),
                    metrics=result.get("metrics"),
                    telemetry=result.get("telemetry") or {},
                    qa_report=result.get("qa_report") or {},
                    output_dir=workspace / "outputs" / "reports",
                    uncertainty_summary=result.get("uncertainty_summary"),
                    requires_human_review=result.get("requires_human_review", False),
                    review_reasons=result.get("review_reasons", []),
                )
        if failures:
            print(f"\nBatch completed with {failures} failed case(s).")
            exit(1)
        print("\nBatch pipeline completed successfully.")
        return

    result = coordinator.process_case(
        input_mri=args.input,
        output_pred=args.output,
        gt_mask=args.ground_truth,
        fallback_to_cpu=args.cpu
    )
    
    if result.get("status") != "SUCCESS":
        print(f"\nPipeline failed or aborted (status={result.get('status')}): {result.get('errors')}")
        exit(1)

    ReportGenerator.generate(
        case_id=result.get("case_id", Path(args.input).stem),
        metrics=result.get("metrics"),
        telemetry=result.get("telemetry") or {},
        qa_report=result.get("qa_report") or {},
        output_dir=workspace / "outputs" / "reports",
        uncertainty_summary=result.get("uncertainty_summary"),
        requires_human_review=result.get("requires_human_review", False),
        review_reasons=result.get("review_reasons", []),
    )
        
    print("\nPipeline completed successfully.")

if __name__ == "__main__":
    main()
