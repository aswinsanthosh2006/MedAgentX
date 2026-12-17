"""
MedAgent-X: Interactive 3D Tumor Viewer
========================================
Interactive tool to demonstrate 3D tumor segmentation to advisors/professors.

Features:
  1. Live 3D interactive rotatable voxel reconstruction (click & drag to spin, scroll to zoom)
  2. Side-by-side comparison of Predicted Tumor vs Expert Ground Truth
  3. Axial, Coronal, and Sagittal orthogonal cross-sections with tumor overlay
  4. Real-time volume statistics (cm3, voxel dimensions, Dice score)

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\show_3d_interactive.py
  .\\.venv\\Scripts\\python.exe scripts\\show_3d_interactive.py --case DUKE_001
  .\\.venv\\Scripts\\python.exe scripts\\show_3d_interactive.py --case DUKE_002
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Slider

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_case(case_id: str):
    case_dir = PROJECT_ROOT / "outputs" / "real_inference" / case_id
    mri_file = case_dir / f"{case_id}_0000.nii.gz"
    pred_file = case_dir / "prediction.nii.gz"
    gt_file = PROJECT_ROOT / "data" / "raw" / "MAMA-MIA" / "segmentations" / "expert" / f"{case_id}.nii.gz"
    
    if not mri_file.exists():
        # Fallback check inside case folder
        candidates = list(case_dir.glob("*_0000.nii.gz"))
        if candidates:
            mri_file = candidates[0]
        else:
            raise FileNotFoundError(f"Cannot find MRI volume for case {case_id} at {case_dir}")

    print(f"[+] Loading MRI volume: {mri_file.name}...")
    mri_img = nib.load(str(mri_file))
    mri_data = mri_img.get_fdata()
    zooms = mri_img.header.get_zooms()[:3]
    voxel_vol_cm3 = np.prod(zooms) / 1000.0

    print(f"[+] Loading Prediction: {pred_file.name}...")
    pred_data = nib.load(str(pred_file)).get_fdata() if pred_file.exists() else np.zeros_like(mri_data)

    gt_data = None
    if gt_file.exists():
        print(f"[+] Loading Ground Truth: {gt_file.name}...")
        gt_data = nib.load(str(gt_file)).get_fdata()

    return mri_data, pred_data, gt_data, zooms, voxel_vol_cm3

def launch_viewer(case_id: str):
    mri_data, pred_data, gt_data, zooms, voxel_vol_cm3 = load_case(case_id)
    
    pred_voxels = int(np.sum(pred_data > 0))
    pred_vol_cm3 = pred_voxels * voxel_vol_cm3
    
    gt_voxels = int(np.sum(gt_data > 0)) if gt_data is not None else 0
    gt_vol_cm3 = gt_voxels * voxel_vol_cm3 if gt_data is not None else 0.0

    # Calculate Dice score if GT exists
    dice_str = "N/A"
    if gt_data is not None and (pred_voxels + gt_voxels) > 0:
        intersection = np.sum((pred_data > 0) & (gt_data > 0))
        dice = (2.0 * intersection) / (pred_voxels + gt_voxels)
        dice_str = f"{dice:.4f}"

    print("=" * 60)
    print(f"  MEDAGENT-X: 3D TUMOR MORPHOLOGY VIEWER - [{case_id}]")
    print("=" * 60)
    print(f"  * Volume Dimensions: {mri_data.shape}")
    print(f"  * Voxel Spacing:     {zooms[0]:.3f} x {zooms[1]:.3f} x {zooms[2]:.3f} mm")
    print(f"  * Predicted Volume:  {pred_vol_cm3:.2f} cm3 ({pred_voxels} voxels)")
    if gt_data is not None:
        print(f"  * Ground Truth Vol:  {gt_vol_cm3:.2f} cm3 ({gt_voxels} voxels)")
        print(f"  * Dice Similarity:   {dice_str}")
    print("=" * 60)
    print("  TIP: Left-click and drag in the 3D views to ROTATE!")
    print("       Right-click and drag or scroll to ZOOM!")
    print("=" * 60)

    # Find tumor centroid for bounding box centering
    active_mask = pred_data if np.any(pred_data > 0) else (gt_data if gt_data is not None and np.any(gt_data > 0) else mri_data)
    coords = np.where(active_mask > 0)
    if len(coords[0]) > 0:
        cx, cy, cz = int(np.mean(coords[0])), int(np.mean(coords[1])), int(np.mean(coords[2]))
    else:
        cx, cy, cz = mri_data.shape[0] // 2, mri_data.shape[1] // 2, mri_data.shape[2] // 2

    # Crop box around tumor for high-speed, smooth 3D voxel rendering
    pad_xy, pad_z = 30, 20
    crop_x = slice(max(0, cx - pad_xy), min(mri_data.shape[0], cx + pad_xy))
    crop_y = slice(max(0, cy - pad_xy), min(mri_data.shape[1], cy + pad_xy))
    crop_z = slice(max(0, cz - pad_z), min(mri_data.shape[2], cz + pad_z))

    sub_pred = (pred_data[crop_x, crop_y, crop_z] > 0)[::2, ::2, ::1]
    sub_gt = (gt_data[crop_x, crop_y, crop_z] > 0)[::2, ::2, ::1] if gt_data is not None else None

    # Dark medical aesthetic
    bg_color = "#0f172a"
    panel_bg = "#1e293b"
    text_color = "#f8fafc"

    fig = plt.figure(figsize=(16, 9), facecolor=bg_color)
    fig.canvas.manager.set_window_title(f"MedAgent-X: 3D Tumor Viewer [{case_id}]")

    # Layout: Top row = 3D reconstructions; Bottom row = Triplanar Cross-Sections
    ax_3d_pred = fig.add_subplot(2, 3, 1, projection="3d", facecolor=panel_bg)
    ax_3d_gt   = fig.add_subplot(2, 3, 2, projection="3d", facecolor=panel_bg)
    ax_info    = fig.add_subplot(2, 3, 3, facecolor=panel_bg)

    ax_ax  = fig.add_subplot(2, 3, 4, facecolor=panel_bg)
    ax_cor = fig.add_subplot(2, 3, 5, facecolor=panel_bg)
    ax_sag = fig.add_subplot(2, 3, 6, facecolor=panel_bg)

    # 1. 3D Predicted Tumor
    colors_pred = np.empty((*sub_pred.shape, 4), dtype=object)
    colors_pred[sub_pred] = [0.96, 0.25, 0.37, 0.85]  # Neon Rose Red
    if np.any(sub_pred):
        ax_3d_pred.voxels(sub_pred, facecolors=colors_pred, edgecolors="#e11d48", linewidth=0.15)
    ax_3d_pred.set_title(f"3D Predicted Tumor Model\nVolume: {pred_vol_cm3:.2f} cm³", color="#f43f5e", fontsize=11, fontweight="bold")
    ax_3d_pred.tick_params(colors="#94a3b8", labelsize=7)
    ax_3d_pred.xaxis.pane.fill = False; ax_3d_pred.yaxis.pane.fill = False; ax_3d_pred.zaxis.pane.fill = False

    # 2. 3D Ground Truth
    if sub_gt is not None and np.any(sub_gt):
        colors_gt = np.empty((*sub_gt.shape, 4), dtype=object)
        colors_gt[sub_gt] = [0.06, 0.73, 0.51, 0.85]  # Emerald Green
        ax_3d_gt.voxels(sub_gt, facecolors=colors_gt, edgecolors="#059669", linewidth=0.15)
        ax_3d_gt.set_title(f"3D Expert Ground Truth\nVolume: {gt_vol_cm3:.2f} cm³", color="#10b981", fontsize=11, fontweight="bold")
    else:
        ax_3d_gt.text(0.5, 0.5, 0.5, "Ground Truth\nNot Available", color="#94a3b8", ha="center", va="center")
        ax_3d_gt.set_title("3D Expert Ground Truth", color="#94a3b8", fontsize=11)
    ax_3d_gt.tick_params(colors="#94a3b8", labelsize=7)
    ax_3d_gt.xaxis.pane.fill = False; ax_3d_gt.yaxis.pane.fill = False; ax_3d_gt.zaxis.pane.fill = False

    # 3. Info / Metrics Panel
    ax_info.axis("off")
    info_text = (
        f"MedAgent-X Inference Metrics\n"
        f"─────────────────────────────\n"
        f"• Patient Case:     {case_id}\n"
        f"• Dice Score:       {dice_str}\n"
        f"• Predicted Vol:    {pred_vol_cm3:.2f} cm³\n"
        f"• Ground Truth Vol: {gt_vol_cm3:.2f} cm³\n"
        f"• Total Voxels:     {pred_voxels:,}\n"
        f"• Voxel Spacing:    {zooms[0]:.2f}×{zooms[1]:.2f}×{zooms[2]:.2f} mm\n"
        f"Mouse Navigation Instructions:\n"
        f"  [+] Drag Left-Click: Spin 3D Tumor\n"
        f"  [+] Drag Right-Click / Scroll: Zoom\n"
        f"  [x] Close window to exit"
    )
    ax_info.text(0.08, 0.90, info_text, color=text_color, fontsize=10, fontfamily="monospace", va="top")

    # Normalization for MRI display
    vals = mri_data[mri_data > 0]
    p1, p99 = (np.percentile(vals, (1.0, 99.0))) if vals.size > 0 else (0, 1)
    mri_disp = np.clip((mri_data - p1) / (p99 - p1 + 1e-6), 0, 1)

    # 4. Axial Slice
    ax_ax.imshow(mri_disp[:, :, cz].T, cmap="gray", origin="lower")
    if np.any(pred_data[:, :, cz] > 0):
        ax_ax.contour(pred_data[:, :, cz].T > 0, colors=["#f43f5e"], linewidths=1.5)
    if gt_data is not None and np.any(gt_data[:, :, cz] > 0):
        ax_ax.contour(gt_data[:, :, cz].T > 0, colors=["#10b981"], linewidths=1.2, linestyles="dashed")
    ax_ax.set_title(f"Axial Cross-Section (Z={cz})", color=text_color, fontsize=10)
    ax_ax.axis("off")

    # 5. Coronal Slice
    ax_cor.imshow(mri_disp[:, cy, :].T, cmap="gray", origin="lower", aspect=zooms[2]/zooms[0])
    if np.any(pred_data[:, cy, :] > 0):
        ax_cor.contour(pred_data[:, cy, :].T > 0, colors=["#f43f5e"], linewidths=1.5)
    if gt_data is not None and np.any(gt_data[:, cy, :] > 0):
        ax_cor.contour(gt_data[:, cy, :].T > 0, colors=["#10b981"], linewidths=1.2, linestyles="dashed")
    ax_cor.set_title(f"Coronal Cross-Section (Y={cy})", color=text_color, fontsize=10)
    ax_cor.axis("off")

    # 6. Sagittal Slice
    ax_sag.imshow(mri_disp[cx, :, :].T, cmap="gray", origin="lower", aspect=zooms[2]/zooms[1])
    if np.any(pred_data[cx, :, :] > 0):
        ax_sag.contour(pred_data[cx, :, :].T > 0, colors=["#f43f5e"], linewidths=1.5)
    if gt_data is not None and np.any(gt_data[cx, :, :] > 0):
        ax_sag.contour(gt_data[cx, :, :].T > 0, colors=["#10b981"], linewidths=1.2, linestyles="dashed")
    ax_sag.set_title(f"Sagittal Cross-Section (X={cx})", color=text_color, fontsize=10)
    ax_sag.axis("off")

    fig.suptitle(f"MedAgent-X: 3D Breast Tumor Segmentation & Morphometry [{case_id}]",
                 color=text_color, fontsize=14, fontweight="bold", y=0.98)

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    print("[+] Launching interactive window. Click and drag in the 3D plots to rotate!")
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="MedAgent-X Interactive 3D Tumor Viewer")
    parser.add_argument("--case", default="DUKE_001", help="Case ID (e.g. DUKE_001, DUKE_002, ISPY1_1001)")
    args = parser.parse_args()
    
    launch_viewer(args.case)

if __name__ == "__main__":
    main()
