"""
IO Module for handling NIfTI volumes.
"""

import os
from pathlib import Path
import numpy as np
import nibabel as nib


class NiftiHandler:
    """Handles safe loading and saving of NIfTI medical image volumes."""

    @staticmethod
    def load(filepath: str | Path) -> tuple[np.ndarray, np.ndarray, tuple]:
        """
        Loads a NIfTI file and returns data array, affine matrix, and spacing.
        
        Args:
            filepath: Path to the .nii or .nii.gz file.
            
        Returns:
            data (np.ndarray): 3D volume array (numpy float32 typically).
            affine (np.ndarray): 4x4 spatial transformation matrix.
            spacing (tuple): Voxel physical spacing (dx, dy, dz).
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"NIfTI file not found: {filepath}")

        image = nib.load(str(filepath))
        data = image.get_fdata(dtype=np.float32)
        affine = image.affine
        spacing = tuple(image.header.get_zooms()[:3])

        return data, affine, spacing

    @staticmethod
    def save(data: np.ndarray, affine: np.ndarray, filepath: str | Path) -> None:
        """
        Saves a 3D numpy array to a NIfTI file with the given affine matrix.
        
        Args:
            data (np.ndarray): 3D volume array.
            affine (np.ndarray): 4x4 spatial transformation matrix.
            filepath: Path where to save the .nii.gz file.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Ensure correct data type for segmentations or standard arrays
        if set(np.unique(data)).issubset({0, 1}):
            data = data.astype(np.uint8)
            
        image = nib.Nifti1Image(data, affine)
        nib.save(image, str(filepath))
