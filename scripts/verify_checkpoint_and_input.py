"""
Priority 0 Diagnostic Script: Checkpoint and Input Verification for MedAgent-X
Inspects fold checkpoints, plans.json, dataset.json, and MAMA-MIA dataset directory.
"""

import os
import sys
import json
import glob
import pathlib
import nibabel as nib
import torch

def inspect_checkpoint(checkpoint_path):
    print(f"\n--- Inspecting Checkpoint: {checkpoint_path} ---")
    if not os.path.exists(checkpoint_path):
        print(f"ERROR: Checkpoint file not found: {checkpoint_path}")
        return None

    # Load checkpoint on CPU safely
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    print("Checkpoint top-level keys:", list(checkpoint.keys()))
    
    trainer_name = checkpoint.get("trainer_name", "N/A")
    epoch = checkpoint.get("epoch", "N/A")
    plans = checkpoint.get("plans", {})
    dataset = checkpoint.get("dataset", {})
    
    print(f"Trainer Name: {trainer_name}")
    print(f"Epoch: {epoch}")
    
    # State dict inspection
    state_dict = checkpoint.get("network_weights") or checkpoint.get("state_dict")
    if state_dict:
        print(f"Total state_dict parameters/layers: {len(state_dict)}")
        sample_key = next(iter(state_dict.keys()))
        sample_shape = state_dict[sample_key].shape
        print(f"Sample parameter '{sample_key}' shape: {sample_shape}")
        
        # Check convolution dimensionality (3D vs 2D)
        is_3d = False
        for k, v in state_dict.items():
            if "conv" in k and hasattr(v, "dim"):
                if v.dim() == 5: # (out_channels, in_channels, d, h, w)
                    is_3d = True
                    break
        print(f"Detected Layer Dimension: {'3D Conv (5D tensor)' if is_3d else '2D Conv (4D tensor)'}")
    else:
        print("WARNING: No 'network_weights' or 'state_dict' key found in checkpoint!")
        
    return {
        "trainer_name": trainer_name,
        "epoch": epoch,
        "is_3d": is_3d if state_dict else None
    }

def inspect_plans_and_dataset(model_dir):
    print(f"\n--- Inspecting Model Metadata in {model_dir} ---")
    dataset_json_path = os.path.join(model_dir, "dataset.json")
    plans_json_path = os.path.join(model_dir, "plans.json")
    
    if os.path.exists(dataset_json_path):
        with open(dataset_json_path, "r") as f:
            ds_info = json.load(f)
        print("dataset.json content:")
        print(json.dumps(ds_info, indent=2))
    else:
        print("ERROR: dataset.json missing")

    if os.path.exists(plans_json_path):
        with open(plans_json_path, "r") as f:
            plans_info = json.load(f)
        print("\nplans.json summary:")
        print("Dataset Name:", plans_info.get("dataset_name"))
        print("Plans Name:", plans_info.get("plans_name"))
        print("Configurations:", list(plans_info.get("configurations", {}).keys()))
        for config_name, config_data in plans_info.get("configurations", {}).items():
            print(f"  Configuration '{config_name}':")
            print(f"    Patch size: {config_data.get('patch_size')}")
            print(f"    Spacing: {config_data.get('spacing')}")
            print(f"    Batch size: {config_data.get('batch_size')}")
            print(f"    Architecture: {config_data.get('architecture', {}).get('network_class_name')}")
    else:
        print("ERROR: plans.json missing")

def inspect_mama_mia_data(mama_mia_dir):
    print(f"\n--- Inspecting MAMA-MIA Dataset Directory: {mama_mia_dir} ---")
    if not os.path.exists(mama_mia_dir):
        print(f"WARNING: Directory {mama_mia_dir} does not exist yet.")
        return

    nii_files = glob.glob(os.path.join(mama_mia_dir, "**", "*.nii.gz"), recursive=True)
    print(f"Total .nii.gz files found in MAMA-MIA: {len(nii_files)}")

    # Group by case/patient
    case_map = {}
    for filepath in nii_files:
        basename = os.path.basename(filepath)
        parent_dir = os.path.basename(os.path.dirname(filepath))
        # e.g., DUKE_019 or similar
        case_map.setdefault(parent_dir, []).append(filepath)

    print(f"Total unique patient/case directories: {len(case_map)}")
    
    # Target case inspection (e.g. DUKE_019 or first available)
    sample_cases = [c for c in case_map.keys() if "DUKE" in c or "ISPY" in c or "NACT" in c][:5]
    print("Sample detected case folders:", sample_cases)

    for case_id in sample_cases[:2]:
        print(f"\nDetails for case folder '{case_id}':")
        for f in case_map[case_id]:
            rel_p = os.path.relpath(f, mama_mia_dir)
            size_mb = os.path.getsize(f) / (1024 * 1024)
            print(f"  - File: {rel_p} ({size_mb:.2f} MB)")
            try:
                img = nib.load(f)
                hdr = img.header
                print(f"    Shape: {img.shape}, Spacing (zooms): {hdr.get_zooms()}, Data dtype: {img.get_data_dtype()}")
            except Exception as e:
                print(f"    Error reading NIfTI header: {e}")

def main():
    print("==================================================")
    print("MedAgent-X Priority 0 Verification Diagnostic")
    print("==================================================")
    
    root = pathlib.Path(__file__).resolve().parent.parent
    model_dir = str(root / "models" / "nnunet" / "full_image_dce_mri_tumor_segmentation")
    inspect_plans_and_dataset(model_dir)
    
    checkpoint_0 = os.path.join(model_dir, "fold_0", "checkpoint_final.pth")
    ckpt_res = inspect_checkpoint(checkpoint_0)
    
    mama_mia_dir = str(root / "data" / "raw" / "MAMA-MIA")
    inspect_mama_mia_data(mama_mia_dir)

    print("\n==================================================")
    print("Verification Diagnostic Complete")
    print("==================================================")

if __name__ == "__main__":
    main()
