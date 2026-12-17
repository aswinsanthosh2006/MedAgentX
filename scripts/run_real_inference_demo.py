import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.coordinator.rule_coordinator import RuleCoordinator

def main():
    case_id = sys.argv[1] if len(sys.argv) > 1 else "DUKE_001"
    phase_suffix = sys.argv[2] if len(sys.argv) > 2 else "0002"
    # Format phase suffix to 4 digits if needed (e.g., '1' -> '0001')
    if phase_suffix.isdigit():
        phase_suffix = f"{int(phase_suffix):04d}"

    print(f"=== MedAgent-X Real Inference Demo ({case_id}, Phase: {phase_suffix}) ===")
    
    # 1. Define inputs
    original_mri_path = Path(rf"E:\Medagentx\data\raw\MAMA-MIA\images\{case_id}\{case_id}_{phase_suffix}.nii.gz")
    original_mask_path = Path(rf"E:\Medagentx\data\raw\MAMA-MIA\segmentations\expert\{case_id}.nii.gz")
    
    if not original_mri_path.exists():
        print(f"[FAIL] Missing input MRI: {original_mri_path}")
        return

    # 2. Setup output directories and nnU-Net compatible filenames
    output_dir = Path(rf"E:\Medagentx\outputs\real_inference\{case_id}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # nnU-Net strictly requires inputs to end with _0000.nii.gz to identify channel 0
    inference_input_mri = output_dir / f"{case_id}_0000.nii.gz"
    inference_output_pred = output_dir / "prediction.nii.gz"
    
    print(f"Copying {original_mri_path.name} to {inference_input_mri.name} for nnU-Net compatibility...")
    shutil.copy2(original_mri_path, inference_input_mri)
    
    # 3. Verify ground truth presence
    gt_mask_arg = str(original_mask_path) if original_mask_path.exists() else None
    if not gt_mask_arg:
        print("[WARNING] Expert ground truth mask not found. Proceeding without metric evaluation.")
    else:
        print(f"Found Expert Mask: {original_mask_path.name}")

    # 4. Run Pipeline via Coordinator
    model_dir = Path(r"E:\Medagentx\models\nnunet\full_image_dce_mri_tumor_segmentation")
    coordinator = RuleCoordinator(model_dir=str(model_dir), mode="real", save_probabilities=True)
    
    print("\nStarting pipeline execution...")
    result = coordinator.process_case(
        input_mri=str(inference_input_mri),
        output_pred=str(inference_output_pred),
        gt_mask=gt_mask_arg
    )
    
    # 5. Save report
    import json
    import numpy as np
    
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)
            
    report_path = output_dir / "inference_report.json"
    with open(report_path, "w") as f:
        json.dump(result, f, indent=4, cls=NumpyEncoder)
        
    print(f"\nDemo finished. Status: {result['status']}")
    print(f"Report saved to: {report_path}")

if __name__ == "__main__":
    main()
