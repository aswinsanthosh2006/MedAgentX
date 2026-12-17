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
    parser.add_argument("--input", required=True, help="Path to input NIfTI image")
    parser.add_argument("--output", required=True, help="Path to output predicted mask NIfTI")
    parser.add_argument("--ground-truth", default=None, help="Path to ground truth expert mask (optional)")
    parser.add_argument("--mode", choices=["synthetic", "single-case", "batch"], default="single-case")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference fallback")
    
    args = parser.parse_args()
    
    workspace = Path(__file__).resolve().parent
    model_dir = workspace / "models" / "nnunet" / "full_image_dce_mri_tumor_segmentation"
    
    coordinator = RuleCoordinator(model_dir=model_dir)
    success = coordinator.process_case(
        input_mri=args.input,
        output_pred=args.output,
        gt_mask=args.ground_truth,
        fallback_to_cpu=args.cpu
    )
    
    if not success:
        print("\nPipeline failed or aborted due to QA/System issues.")
        exit(1)
        
    print("\nPipeline completed successfully.")

if __name__ == "__main__":
    main()
