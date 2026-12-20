"""
Multi-Scale MC-Dropout Uncertainty Quantification (AGENT-DIFF-X Eqs. 7-10)
plus corrected true epistemic uncertainty metrics (predictive variance & BALD)
clearly labeled as extensions over the paper's Eq. (7).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, binary_erosion


def enable_mc_dropout(model: nn.Module) -> None:
    """Keep model in eval() mode (fixes BatchNorm) while activating Dropout layers."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


def _binary_dice_np(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    total = a.sum() + b.sum()
    if total == 0:
        return 1.0
    return float((2.0 * inter) / total)


def _mean_surface_distance(mask: np.ndarray) -> float:
    """Proxy surface spread metric for Eq. (10) boundary consistency."""
    if not np.any(mask):
        return 0.0
    eroded = binary_erosion(mask)
    surface = np.logical_xor(mask, eroded)
    if not np.any(surface):
        return 0.0
    # Centroid-to-surface radius mean for fast per-sample boundary summary
    coords = np.argwhere(surface)
    centroid = coords.mean(axis=0)
    return float(np.linalg.norm(coords - centroid, axis=1).mean())


def compute_uncertainty_from_samples(
    fg_probs: np.ndarray,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> dict:
    """
    Compute Eqs. (7)-(10) + corrected epistemic metrics from K stochastic
    foreground probability volumes `fg_probs` of shape (K, D, H, W).
    """
    if fg_probs.ndim != 4:
        raise ValueError(f"Expected (K, D, H, W), got {fg_probs.shape}")
    k = fg_probs.shape[0]
    p = np.clip(fg_probs.astype(np.float32), eps, 1.0 - eps)
    p_bar = p.mean(axis=0)

    # Eq. (7) as written in paper: mean_k p_k*(1 - p_k) (actually expected Bernoulli variance)
    u_epi_paper_map = (p * (1.0 - p)).mean(axis=0)

    # Corrected epistemic uncertainty metrics (clearly separated)
    u_epi_var_map = p.var(axis=0)

    # Eq. (8): Predictive entropy H(x) = -sum_c p_bar_c * log(p_bar_c) (natural log, normalized by ln 2)
    entropy_raw = -(p_bar * np.log(p_bar) + (1.0 - p_bar) * np.log(1.0 - p_bar))
    entropy_norm = entropy_raw / np.log(2.0)

    # BALD mutual information: H(p_bar) - mean_k H(p_k)
    pass_entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)
    u_bald_map = np.maximum(entropy_norm - pass_entropy.mean(axis=0), 0.0)

    # Binary masks for Eqs. (9) and (10)
    masks = p >= threshold
    # Eq. (9): U_struct = 1 - mean pairwise DSC
    if k >= 2:
        pair_dscs = [
            _binary_dice_np(masks[i], masks[j])
            for i in range(k)
            for j in range(i + 1, k)
        ]
        u_struct = float(1.0 - np.mean(pair_dscs))
    else:
        u_struct = 0.0

    # Eq. (10): U_bnd = std(surface metric across K samples)
    if k >= 2:
        surf_vals = [_mean_surface_distance(masks[i]) for i in range(k)]
        u_bnd = float(np.std(surf_vals))
    else:
        u_bnd = 0.0

    # Spatial boundary ambiguity map B(x): distance-weighted uncertainty near predicted edge
    mean_mask = p_bar >= threshold
    if np.any(mean_mask):
        dist_out = distance_transform_edt(~mean_mask)
        dist_in = distance_transform_edt(mean_mask)
        bnd_dist = np.minimum(dist_out, dist_in)
        boundary_ambiguity_map = np.exp(-bnd_dist / 2.0).astype(np.float32) * entropy_norm
    else:
        boundary_ambiguity_map = np.zeros_like(entropy_norm, dtype=np.float32)

    return {
        "mean_prob_map": p_bar.astype(np.float32),
        "u_epi_paper_map": u_epi_paper_map.astype(np.float32),
        "u_epi_var_map": u_epi_var_map.astype(np.float32),
        "u_bald_map": u_bald_map.astype(np.float32),
        "entropy_map": entropy_norm.astype(np.float32),
        "boundary_ambiguity_map": boundary_ambiguity_map,
        "summary": {
            "u_epi_paper": float(u_epi_paper_map.mean()),
            "u_epi_var": float(u_epi_var_map.mean()),
            "u_bald": float(u_bald_map.mean()),
            "mean_entropy": float(entropy_norm.mean()),
            "mean_boundary_ambiguity": float(boundary_ambiguity_map.mean()),
            "u_struct": u_struct,
            "u_bnd": u_bnd,
            "k_passes": int(k),
        },
    }


@torch.no_grad()
def run_mc_dropout_uncertainty(
    model: nn.Module,
    y_t: torch.Tensor,
    timesteps: torch.Tensor,
    x_mri: torch.Tensor,
    k_passes: int = 5,
    threshold: float = 0.5,
) -> dict:
    """Execute K stochastic MC-dropout forward passes and compute Eqs. (7)-(10)."""
    enable_mc_dropout(model)
    samples = []
    for _ in range(k_passes):
        out = model(y_t, timesteps, x_mri)
        prob_fg = F.softmax(out["seg_logits"].float(), dim=1)[0, 1]
        samples.append(prob_fg.cpu().numpy())
    fg_probs = np.stack(samples, axis=0)
    return compute_uncertainty_from_samples(fg_probs, threshold=threshold)
