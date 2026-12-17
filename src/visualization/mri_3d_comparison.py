"""
Visualization module for Before-and-After 3D MRI Comparison.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import sys

# Add root path if NiftiHandler is needed
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.io.nifti_handler import NiftiHandler

class MRI3DComparisonVisualizer:
    @staticmethod
    def _create_overlay_cmap():
        """Creates a semi-transparent red colormap for the tumor overlay."""
        # Base colors: RGBA
        cmap = np.zeros((256, 4))
        cmap[:, 0] = 1.0  # Red
        cmap[:, 3] = np.linspace(0, 0.6, 256)  # Alpha from 0 to 0.6
        return ListedColormap(cmap)

    @staticmethod
    def _get_mid_slices(data, mask=None):
        if mask is not None and np.any(mask):
            z, y, x = np.where(mask)
            cz, cy, cx = int(np.median(z)), int(np.median(y)), int(np.median(x))
        else:
            cz, cy, cx = [d // 2 for d in data.shape]
        
        return cz, cy, cx

    @staticmethod
    def plot_before_after(mri_data: np.ndarray, 
                          pred_mask: np.ndarray, 
                          save_path: str):
        """Generates Panel A (Before) and Panel B (After) comparison."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        cz, cy, cx = MRI3DComparisonVisualizer._get_mid_slices(mri_data, pred_mask)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        fig.patch.set_facecolor('#1e1e1e')
        for ax in axes:
            ax.set_facecolor('#1e1e1e')
            ax.axis('off')
            
        mri_slice = mri_data[:, :, cx]
        pred_slice = pred_mask[:, :, cx] if pred_mask is not None else None
        
        # Panel A - Before
        axes[0].imshow(mri_slice, cmap='gray', origin='lower')
        axes[0].set_title("Before — Input MRI (Sagittal)", color='white', pad=15)
        
        # Panel B - After
        axes[1].imshow(mri_slice, cmap='gray', origin='lower')
        if pred_slice is not None and np.any(pred_slice):
            red_cmap = MRI3DComparisonVisualizer._create_overlay_cmap()
            axes[1].imshow(pred_slice, cmap=red_cmap, origin='lower', alpha=0.5)
        axes[1].set_title("After — Predicted Tumour Segmentation", color='white', pad=15)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=200, facecolor='#1e1e1e', bbox_inches='tight')
        plt.close(fig)

    @staticmethod
    def plot_orthogonal(mri_data: np.ndarray, 
                        pred_mask: np.ndarray, 
                        save_path: str):
        """Generates Panel C (Three-plane comparison)."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        cz, cy, cx = MRI3DComparisonVisualizer._get_mid_slices(mri_data, pred_mask)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.patch.set_facecolor('#1e1e1e')
        
        titles = ["Axial", "Coronal", "Sagittal"]
        mri_slices = [mri_data[cz, :, :], mri_data[:, cy, :], mri_data[:, :, cx]]
        
        if pred_mask is not None:
            pred_slices = [pred_mask[cz, :, :], pred_mask[:, cy, :], pred_mask[:, :, cx]]
        else:
            pred_slices = [None, None, None]
            
        red_cmap = MRI3DComparisonVisualizer._create_overlay_cmap()
        
        for i in range(3):
            # Top row: Before
            ax = axes[0, i]
            ax.axis('off')
            ax.imshow(mri_slices[i], cmap='gray', origin='lower')
            ax.set_title(f"Original {titles[i]}", color='white')
            
            # Bottom row: After
            ax = axes[1, i]
            ax.axis('off')
            ax.imshow(mri_slices[i], cmap='gray', origin='lower')
            if pred_slices[i] is not None and np.any(pred_slices[i]):
                ax.imshow(pred_slices[i], cmap=red_cmap, origin='lower', alpha=0.5)
            ax.set_title(f"Predicted {titles[i]}", color='white')
            
        plt.tight_layout()
        plt.savefig(save_path, dpi=200, facecolor='#1e1e1e', bbox_inches='tight')
        plt.close(fig)

    @staticmethod
    def save_metadata(case_id: str, 
                      input_path: str, 
                      pred_path: str, 
                      shape: tuple, 
                      spacing: tuple, 
                      tumor_voxels: int, 
                      is_synthetic: bool, 
                      save_path: str):
        """Generates Panel D (Metadata) in JSON format."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        voxel_vol_cm3 = float(np.prod(spacing)) / 1000.0
        tumor_vol_cm3 = float(tumor_voxels * voxel_vol_cm3)
        
        meta = {
            "case_id": case_id,
            "input_mri_path": str(input_path),
            "predicted_mask_path": str(pred_path) if pred_path else None,
            "volume_dimensions": list(shape),
            "voxel_spacing_mm": list(spacing),
            "segmented_voxel_count": int(tumor_voxels),
            "predicted_tumor_volume_cm3": round(tumor_vol_cm3, 3),
            "is_synthetic": is_synthetic,
            "warning": "SYNTHETIC DEMONSTRATION - NOT A REAL PREDICTION" if is_synthetic else "Review required for clinical validity."
        }
        
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))

    @classmethod
    def generate_full_visualization(cls, 
                                    mri_path: str, 
                                    pred_path: str, 
                                    output_dir: str, 
                                    case_id: str, 
                                    is_synthetic: bool = False):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Loading MRI: {mri_path}")
        mri_data, mri_affine, mri_spacing = NiftiHandler.load(mri_path)
        
        pred_data = None
        tumor_voxels = 0
        if pred_path and Path(pred_path).exists():
            print(f"Loading Prediction: {pred_path}")
            pred_data, pred_affine, pred_spacing = NiftiHandler.load(pred_path)
            
            if mri_data.shape != pred_data.shape:
                raise ValueError(f"Shape mismatch: MRI {mri_data.shape}, Prediction {pred_data.shape}")
            if not np.allclose(mri_affine, pred_affine, atol=1e-3):
                raise ValueError("Affine mismatch between MRI and Prediction")
                
            tumor_voxels = int(np.sum(pred_data > 0))
        else:
            print("No valid prediction mask provided or found. Visualizing input only.")
            
        print("Generating Before/After Panel...")
        cls.plot_before_after(mri_data, pred_data, str(output_dir / "before_after_3d.png"))
        
        print("Generating Orthogonal Slices Panel...")
        cls.plot_orthogonal(mri_data, pred_data, str(output_dir / "orthogonal_slices.png"))
        
        print("Saving Metadata Panel...")
        cls.save_metadata(case_id, mri_path, pred_path, mri_data.shape, mri_spacing, 
                          tumor_voxels, is_synthetic, str(output_dir / "visualization_metadata.json"))
        
        print(f"Visualization complete. Output saved to {output_dir}")
