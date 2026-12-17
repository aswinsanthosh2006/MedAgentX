import argparse
from pathlib import Path
import sys

# Add root path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.visualization.mri_3d_comparison import MRI3DComparisonVisualizer

def main():
    parser = argparse.ArgumentParser(description="Generate Before/After 3D MRI Visualization")
    parser.add_argument("--mri", required=True, help="Path to input MRI NIfTI file")
    parser.add_argument("--pred", help="Path to predicted tumor mask NIfTI file")
    parser.add_argument("--case_id", required=True, help="Case identifier")
    parser.add_argument("--output_dir", required=True, help="Directory to save the visualization")
    parser.add_argument("--synthetic", action="store_true", help="Flag if this is a synthetic demonstration")
    
    args = parser.parse_args()
    
    try:
        MRI3DComparisonVisualizer.generate_full_visualization(
            mri_path=args.mri,
            pred_path=args.pred,
            output_dir=args.output_dir,
            case_id=args.case_id,
            is_synthetic=args.synthetic
        )
    except Exception as e:
        print(f"FAILED to generate visualization: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
