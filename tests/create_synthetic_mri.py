"""
Synthetic 3D Breast MRI Generator for Software Pipeline Testing.
Creates a volume with realistic synthetic anatomy (chest wall, two breasts)
and a synthetic tumor lesion.
Used exclusively for initial code validation prior to real MRI dataset availability.
"""
import os
from pathlib import Path
import numpy as np
from scipy import ndimage
import nibabel as nib


def generate_synthetic_data(output_dir=None):
    if output_dir is None:
        project_root = Path(__file__).resolve().parent.parent
        output_dir = project_root / "data" / "raw"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Define volume dimensions
    # Typical bilateral breast MRI is roughly 256x256x96 to 512x512x160
    # We use a moderate size for fast tests while keeping realistic proportions
    shape = (256, 256, 96)
    print(f"[INFO] Generating high-fidelity synthetic 3D volume of shape: {shape}")
    
    # 2. Base noise and tissue signal
    np.random.seed(42)
    # Background (air)
    mri_data = np.random.normal(loc=5.0, scale=3.0, size=shape)
    
    # Coordinates (z, y, x) - Note: standard medical orientation often maps:
    # x: left-right, y: anterior-posterior, z: superior-inferior
    z, y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing='ij')
    
    # 3. Chest wall / Torso
    # Torso is the back half (y < 120), slightly curved
    torso_mask = y < (120 - 20 * np.cos((x - 128) / 128.0 * np.pi / 2))
    mri_data[torso_mask] = np.random.normal(loc=120.0, scale=15.0, size=np.sum(torso_mask))
    
    # 4. Breasts
    # Two ellipsoids on the chest wall
    left_breast_dist = ((x - 70)/60)**2 + ((y - 120)/80)**2 + ((z - 128)/70)**2
    right_breast_dist = ((x - 186)/60)**2 + ((y - 120)/80)**2 + ((z - 128)/70)**2
    
    breast_mask = (left_breast_dist <= 1.0) | (right_breast_dist <= 1.0)
    # Breast tissue has glandular and fatty regions. We simulate some heterogeneity.
    glandular_noise = np.random.normal(loc=0, scale=25.0, size=shape)
    smoothed_noise = ndimage.gaussian_filter(glandular_noise, sigma=3)
    
    mri_data[breast_mask & ~torso_mask] = 160.0 + smoothed_noise[breast_mask & ~torso_mask] * 3.0
    
    # Add a skin line (high intensity edge)
    skin_mask = ((left_breast_dist > 0.85) & (left_breast_dist <= 1.0)) | \
                ((right_breast_dist > 0.85) & (right_breast_dist <= 1.0))
    mri_data[skin_mask & ~torso_mask] = np.random.normal(loc=200.0, scale=10.0, size=np.sum(skin_mask & ~torso_mask))
    
    # 5. Synthetic tumor lesion (hyperintense, irregular)
    gt_mask = np.zeros(shape, dtype=np.uint8)
    tumor_center = (80, 160, 140) # Inside left breast
    
    # Add some irregular shape by combining spheres
    t_dist1 = ((x - tumor_center[0])/12)**2 + ((y - tumor_center[1])/15)**2 + ((z - tumor_center[2])/12)**2
    t_dist2 = ((x - tumor_center[0] - 5)/10)**2 + ((y - tumor_center[1] + 5)/12)**2 + ((z - tumor_center[2] + 4)/10)**2
    
    tumor_indices = (t_dist1 <= 1.0) | (t_dist2 <= 1.0)
    gt_mask[tumor_indices] = 1
    
    # Hyperintense contrast mimicking DCE-MRI uptake
    mri_data[tumor_indices] = 450.0 + np.random.normal(loc=0, scale=20.0, size=np.sum(tumor_indices))
    
    # Smooth the whole image slightly to simulate MRI point-spread function
    mri_data = ndimage.gaussian_filter(mri_data, sigma=0.5)
    
    # Clip negative values
    mri_data = np.clip(mri_data, a_min=0, a_max=None).astype(np.float32)
    
    # 6. Create affine spatial matrix (typical 0.8mm x 0.8mm x 1.1mm)
    affine = np.array([
        [0.8, 0.0, 0.0, 0.0],
        [0.0, 0.8, 0.0, 0.0],
        [0.0, 0.0, 1.1, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ])
    
    # 7. Save NIfTI files
    mri_nifti = nib.Nifti1Image(mri_data, affine)
    gt_nifti = nib.Nifti1Image(gt_mask, affine)
    
    mri_path = output_dir / "synthetic_mri.nii.gz"
    gt_path = output_dir / "synthetic_gt.nii.gz"
    
    nib.save(mri_nifti, str(mri_path))
    nib.save(gt_nifti, str(gt_path))
    
    print(f"[SUCCESS] Synthetic MRI saved to: {mri_path}")
    print(f"[SUCCESS] Synthetic GT Mask saved to: {gt_path}")
    print(f"[METADATA] MRI min={mri_data.min():.2f}, max={mri_data.max():.2f}, mean={mri_data.mean():.2f}")
    print(f"[METADATA] Tumor voxels count: {np.sum(gt_mask)}")
    
    return mri_path, gt_path


if __name__ == "__main__":
    generate_synthetic_data()
