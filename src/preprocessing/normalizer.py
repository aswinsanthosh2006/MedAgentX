"""
Normalizer Agent for adapting MRI volumes to model expectations.
"""

import numpy as np


class Normalizer:
    """
    Preprocesses the data by performing intensity normalization matching
    the nnU-Net's expected Z-score normalization for T1/DCE phase.
    Spatial resampling is assumed to be handled by nnU-Net internally, 
    but we can optionally apply basic intensity clipping/scaling here.
    """

    @staticmethod
    def normalize(data: np.ndarray, apply_zscore: bool = True) -> np.ndarray:
        """
        Applies z-score normalization over the foreground of the image.
        Foreground is heuristically defined as values > 0.
        
        Args:
            data: 3D input volume.
            apply_zscore: Whether to apply Z-score normalization.
            
        Returns:
            Normalized 3D volume.
        """
        if not apply_zscore:
            return data

        mask = data > 0
        if not np.any(mask):
            return data  # Fallback if entirely empty

        mean_val = np.mean(data[mask])
        std_val = np.std(data[mask])
        
        if std_val == 0:
            return data

        normalized = np.copy(data)
        normalized[mask] = (data[mask] - mean_val) / std_val
        
        return normalized
