"""
Tri-planar visualization for 3D MRI volumes and overlays.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class SliceOverlayVisualizer:
    """Generates axial, coronal, and sagittal slice overlays for explainability."""

    @staticmethod
    def generate_triplanar_figure(mri_data: np.ndarray, 
                                  pred_mask: np.ndarray = None, 
                                  gt_mask: np.ndarray = None, 
                                  save_path: str = None) -> None:
        """
        Creates a figure showing the middle slice of all 3 orthogonal planes.
        
        Args:
            mri_data: 3D background image.
            pred_mask: 3D prediction binary mask (optional).
            gt_mask: 3D ground truth binary mask (optional).
            save_path: Location to save the .png file.
        """
        # Find center of volume or center of mass of prediction
        if pred_mask is not None and np.any(pred_mask):
            z, y, x = np.where(pred_mask)
            cz, cy, cx = int(np.median(z)), int(np.median(y)), int(np.median(x))
        else:
            cz, cy, cx = [dim // 2 for dim in mri_data.shape]

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Axial, Coronal, Sagittal slices
        slices = [
            (mri_data[cz, :, :], "Axial"),
            (mri_data[:, cy, :], "Coronal"),
            (mri_data[:, :, cx], "Sagittal")
        ]
        
        for i, (slc, title) in enumerate(slices):
            axes[i].imshow(slc, cmap="gray", origin="lower")
            axes[i].set_title(title)
            axes[i].axis("off")
            
            # Add contours if masks exist
            if gt_mask is not None:
                gt_slc = [gt_mask[cz, :, :], gt_mask[:, cy, :], gt_mask[:, :, cx]][i]
                if np.any(gt_slc):
                    axes[i].contour(gt_slc, colors="green", levels=[0.5], linewidths=1.5, alpha=0.7)
                    
            if pred_mask is not None:
                pred_slc = [pred_mask[cz, :, :], pred_mask[:, cy, :], pred_mask[:, :, cx]][i]
                if np.any(pred_slc):
                    axes[i].contour(pred_slc, colors="red", levels=[0.5], linewidths=1.5, alpha=0.7)
                    
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()
