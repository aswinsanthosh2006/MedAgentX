"""
Dynamic Resource Manager reproducing AGENT-DIFF-X Eqs. (17)-(19) & runtime tier detection.
"""

from __future__ import annotations

import numpy as np
import psutil
import torch


def detect_hardware_profile() -> dict:
    """Detect runtime GPU/CPU/RAM capabilities and assign paper deployment tier."""
    ram = psutil.virtual_memory()
    profile = {
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(ram.total / (1024 ** 3), 2),
        "ram_available_gb": round(ram.available / (1024 ** 3), 2),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "compute_capability": None,
        "vram_total_mb": 0.0,
        "vram_free_mb": 0.0,
        "bf16_supported": False,
        "recommended_tier": 3,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info()
        vram_gb = total_b / (1024 ** 3)
        profile.update({
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "vram_total_mb": round(total_b / (1024 ** 2), 1),
            "vram_free_mb": round(free_b / (1024 ** 2), 1),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "recommended_tier": 1 if vram_gb >= 16.0 else 2 if vram_gb >= 5.0 else 3,
        })
    return profile


def compute_roi_priorities(
    u_epi_rois: np.ndarray,
    u_bnd_rois: np.ndarray,
    u_struct_rois: np.ndarray,
    diag_sig_rois: np.ndarray,
    w_u: float = 0.35,
    w_b: float = 0.25,
    w_s: float = 0.20,
    w_d: float = 0.20,
) -> np.ndarray:
    """Eq. (17): Per-ROI priority score pi_i."""
    return (
        w_u * np.asarray(u_epi_rois, dtype=np.float32)
        + w_b * np.asarray(u_bnd_rois, dtype=np.float32)
        + w_s * np.asarray(u_struct_rois, dtype=np.float32)
        + w_d * np.asarray(diag_sig_rois, dtype=np.float32)
    )


def allocate_capped_simplex(
    priorities: np.ndarray,
    r_total: float,
    r_min: float = 0.1,
    r_max: float = 2.0,
) -> np.ndarray:
    """Eqs. (18)-(19): Normalized clipped resource allocation summing to r_total."""
    clipped = np.clip(np.asarray(priorities, dtype=np.float32), r_min, r_max)
    denom = float(clipped.sum())
    if denom <= 0.0:
        return np.full_like(clipped, r_total / max(len(clipped), 1))
    return (clipped / denom) * float(r_total)
