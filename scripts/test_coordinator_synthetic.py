import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.coordinator.rule_coordinator import RuleCoordinator

def main():
    print("=== MedAgent-X Synthetic Pipeline Test ===")
    
    # 1. Define inputs
    synthetic_mri_path = Path(r"E:\Medagentx\data\raw\synthetic\synthetic_mri.nii.gz")
    synthetic_gt_path = Path(r"E:\Medagentx\data\raw\synthetic\synthetic_gt.nii.gz")
    
    if not synthetic_mri_path.exists():
        print(f"[FAIL] Missing synthetic MRI: {synthetic_mri_path}")
        print("Please run scripts/run_synthetic_pipeline.py first to generate the synthetic data.")
        return

    # 2. Setup output directories
    output_dir = Path(r"E:\Medagentx\outputs\synthetic_inference")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    inference_output_pred = output_dir / "synthetic_prediction.nii.gz"
    
    print(f"Testing RuleCoordinator in 'synthetic' mode...")
    
    # 3. Run Pipeline via Coordinator (Synthetic Mode avoids PyTorch/nnU-Net completely)
    coordinator = RuleCoordinator(model_dir=None, mode="synthetic")
    
    print("\nStarting pipeline execution...")
    result = coordinator.process_case(
        input_mri=str(synthetic_mri_path),
        output_pred=str(inference_output_pred),
        gt_mask=str(synthetic_gt_path) if synthetic_gt_path.exists() else None
    )
    
    # 4. Save report
    report_path = output_dir / "synthetic_pipeline_report.json"
    with open(report_path, "w") as f:
        json.dump(result, f, indent=4, default=lambda x: float(x) if hasattr(x, "item") else str(x))
        
    print(f"\nSynthetic Demo finished. Status: {result['status']}")
    print(f"Report saved to: {report_path}")
    
    if result["metrics"]:
        print(f"Metrics Calculated: Dice={result['metrics'].get('dice', 0):.4f}, IoU={result['metrics'].get('iou', 0):.4f}")

if __name__ == "__main__":
    main()
