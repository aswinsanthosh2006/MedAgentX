"""
Uncertainty estimation for MedAgent-X.

Primary method: predictive entropy from nnU-Net softmax probabilities (.npz).
Fallback method: boundary-distance heuristic from a hard labelmap.

The boundary heuristic is NOT predictive entropy and must not be reported
as calibrated uncertainty. It is retained only as a visualisation aid when
probabilities are unavailable.
"""

from pathlib import Path
import numpy as np


class UncertaintyMap:
    """Generates uncertainty maps from nnU-Net softmax probabilities or
    from a hard-label boundary heuristic when probabilities are absent."""

    # ── Primary: entropy from softmax probabilities ───────────────────────────

    @staticmethod
    def from_probabilities(
        npz_path: str | Path,
        predicted_mask: np.ndarray = None,
        high_entropy_threshold: float = 0.5,
    ) -> dict:
        """
        Compute normalised voxel-wise predictive entropy from an nnU-Net
        probability .npz file.

        nnU-Net v2 stores probabilities as a compressed array with key
        'probabilities', shape (C, D, H, W), dtype float32, where C is the
        number of classes (2 for binary tumour segmentation).

        Normalised binary entropy:
            H(v) = -(p0 * log2(p0) + p1 * log2(p1))
        where log2(0) is treated as 0 (0 * log(0) = 0 by convention).

        Args:
            npz_path:               Path to the .npz file produced by nnU-Net.
            predicted_mask:         Optional hard labelmap array (C,D,H,W) or
                                    (D,H,W) used to compute within-tumour entropy.
            high_entropy_threshold: Voxels with entropy above this value are
                                    counted as high-uncertainty (0–1 scale).

        Returns:
            dict with:
                entropy_map (np.ndarray float32, shape D×H×W): voxel entropy
                mean_entropy (float): mean over all valid voxels
                mean_entropy_in_tumor (float | None): mean entropy inside
                    the predicted tumour region; None if mask empty or absent
                high_entropy_fraction (float): fraction of voxels above threshold
                threshold_used (float)
                source (str): 'probabilities'
                warnings (list[str])
        """
        warnings = []
        npz_path = Path(npz_path)

        if not npz_path.exists():
            raise FileNotFoundError(f"Probability file not found: {npz_path}")

        try:
            data = np.load(str(npz_path))
        except Exception as exc:
            raise RuntimeError(f"Could not load .npz file {npz_path}: {exc}")

        # nnU-Net v2 uses the key 'probabilities'
        if "probabilities" not in data:
            available = list(data.keys())
            raise KeyError(
                f"Expected key 'probabilities' in .npz, found: {available}. "
                "This may be an older nnU-Net version; check the wrapper."
            )

        probs = data["probabilities"].astype(np.float32)   # (C, D, H, W)

        if probs.ndim != 4:
            raise ValueError(
                f"Expected 4-D probability array (C,D,H,W), got shape {probs.shape}."
            )

        n_classes, *spatial = probs.shape

        if n_classes < 2:
            warnings.append(
                f"Only {n_classes} class in probability array; "
                "entropy will be trivially zero."
            )

        # Clamp to avoid log(0); values must be in [eps, 1]
        eps = np.finfo(np.float32).eps
        probs = np.clip(probs, eps, 1.0)

        # Normalise each voxel so probabilities sum to 1 (handles float drift)
        probs = probs / probs.sum(axis=0, keepdims=True)

        # Voxel-wise Shannon entropy, normalised to [0, 1] by dividing by log2(C)
        log2_probs = np.log2(probs)                        # (C, D, H, W)
        entropy_map = -np.sum(probs * log2_probs, axis=0) # (D, H, W)
        if n_classes > 1:
            entropy_map = entropy_map / np.log2(n_classes)
        entropy_map = entropy_map.astype(np.float32)

        mean_entropy = float(entropy_map.mean())

        # Within-tumour entropy
        mean_entropy_in_tumor = None
        if predicted_mask is not None:
            try:
                mask = np.array(predicted_mask)
                if mask.ndim == 4:         # (C, D, H, W) → take label channel
                    mask = mask.argmax(axis=0)
                # nnU-Net outputs (Z, Y, X) while Nibabel loads (X, Y, Z)
                if mask.shape != entropy_map.shape and mask.shape == entropy_map.shape[::-1]:
                    entropy_map = np.transpose(entropy_map, (2, 1, 0))

                if mask.shape == entropy_map.shape:
                    tumor_voxels = entropy_map[mask > 0]
                    if tumor_voxels.size > 0:
                        mean_entropy_in_tumor = float(tumor_voxels.mean())
                    else:
                        warnings.append("Predicted mask is empty; within-tumour entropy is undefined.")
                else:
                    warnings.append(
                        f"Spatial shape mismatch between entropy map {entropy_map.shape} and mask {mask.shape}."
                    )
            except Exception as exc:
                warnings.append(f"Could not compute within-tumour entropy: {exc}")

        high_entropy_fraction = float(
            (entropy_map > high_entropy_threshold).mean()
        )

        return {
            "entropy_map":             entropy_map,
            "mean_entropy":            mean_entropy,
            "mean_entropy_in_tumor":   mean_entropy_in_tumor,
            "high_entropy_fraction":   high_entropy_fraction,
            "threshold_used":          high_entropy_threshold,
            "source":                  "probabilities",
            "warnings":                warnings,
        }

    # ── Fallback: boundary heuristic ──────────────────────────────────────────

    @staticmethod
    def generate_boundary_heuristic(pred_mask: np.ndarray) -> np.ndarray:
        """
        Creates a pseudo-uncertainty shell around the hard-label boundary.

        This is NOT predictive entropy. Use it only for visualisation when
        softmax probabilities are unavailable. Do not report it as a
        calibrated uncertainty estimate.

        Returns:
            float32 array of the same shape as pred_mask, with 1.0 at
            boundary voxels and 0.0 elsewhere.
        """
        from scipy.ndimage import morphological_gradient

        if not np.any(pred_mask):
            return np.zeros_like(pred_mask, dtype=np.float32)

        boundary = morphological_gradient(
            (pred_mask > 0).astype(np.uint8), size=(3, 3, 3)
        )
        return boundary.astype(np.float32)
