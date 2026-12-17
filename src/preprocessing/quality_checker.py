"""
Quality Checker Agent for Pre-inference Validation.
"""

import numpy as np


class QualityChecker:
    """
    Validates the spatial geometry, missing data, intensity sanity,
    and affine integrity of an input MRI volume before processing.
    """

    @staticmethod
    def check_volume(
        data: np.ndarray,
        spacing: tuple,
        filepath: str = "Unknown",
        affine: np.ndarray = None,
    ) -> dict:
        """
        Runs quality checks on a 3D NIfTI data array.

        Args:
            data:     The 3D numpy array.
            spacing:  The voxel spacing (dx, dy, dz).
            filepath: Path for logging reference.
            affine:   Optional 4×4 affine matrix from the NIfTI header.

        Returns:
            dict: Structured quality assessment report with a 'checks' sub-dict,
                  intensity statistics, warnings, and errors.
        """
        checks = {
            "file_readable":    True,   # file was readable; we received data
            "dimensions_valid": False,
            "spacing_valid":    False,
            "finite_values":    False,
            "non_empty":        False,
            "affine_valid":     None,   # None if not supplied
        }

        report = {
            "status":   "PASS",
            "filepath": str(filepath),
            "shape":    list(data.shape) if hasattr(data, "shape") else None,
            "spacing":  list(spacing) if spacing is not None else None,
            "checks":   checks,
            "intensity_stats": {},
            "warnings": [],
            "errors":   [],
        }

        # ── 0. Data-type check ────────────────────────────────────────────────
        if not np.issubdtype(data.dtype, np.number):
            report["errors"].append(f"Expected numeric data, got dtype={data.dtype}.")
            report["status"] = "FAIL"
            return report

        # ── 1. Dimensionality check ───────────────────────────────────────────
        if getattr(data, "ndim", None) == 3:
            checks["dimensions_valid"] = True
        else:
            report["errors"].append(
                f"Expected 3D volume, got ndim={getattr(data, 'ndim', '?')}."
            )
            report["status"] = "FAIL"

        # ── 2. Spacing check ──────────────────────────────────────────────────
        try:
            if len(spacing) == 3 and all(
                np.isfinite(s) and s > 0 for s in spacing
            ):
                checks["spacing_valid"] = True
            else:
                report["errors"].append(
                    f"Spacing must be 3 positive finite values, got {spacing}."
                )
                report["status"] = "FAIL"
        except Exception:
            report["errors"].append(f"Invalid spacing format: {spacing}.")
            report["status"] = "FAIL"

        # ── 3. Finite-values check ────────────────────────────────────────────
        if np.isnan(data).any() or np.isinf(data).any():
            report["errors"].append("Volume contains NaN or Inf values.")
            report["status"] = "FAIL"
        else:
            checks["finite_values"] = True

        # ── 4. Empty-volume check ─────────────────────────────────────────────
        if data.size == 0 or np.all(data == 0):
            report["errors"].append("Volume is completely empty (all zeros).")
            report["status"] = "FAIL"
        else:
            checks["non_empty"] = True

        # ── 5. Affine check (optional) ────────────────────────────────────────
        if affine is not None:
            try:
                aff = np.array(affine, dtype=np.float64)
                if aff.shape != (4, 4):
                    report["errors"].append(
                        f"Affine must be 4×4, got shape {aff.shape}."
                    )
                    report["status"] = "FAIL"
                    checks["affine_valid"] = False
                elif not np.all(np.isfinite(aff)):
                    report["errors"].append("Affine contains non-finite values.")
                    report["status"] = "FAIL"
                    checks["affine_valid"] = False
                elif abs(np.linalg.det(aff)) < 1e-6:
                    report["errors"].append(
                        "Affine determinant is near zero — singular or degenerate transform."
                    )
                    report["status"] = "FAIL"
                    checks["affine_valid"] = False
                else:
                    checks["affine_valid"] = True
            except Exception as exc:
                report["warnings"].append(f"Affine check failed unexpectedly: {exc}")
                checks["affine_valid"] = False

        # ── 6. Intensity statistics ───────────────────────────────────────────
        try:
            nonzero = data[data != 0]
            report["intensity_stats"] = {
                "min":    float(data.min()),
                "max":    float(data.max()),
                "mean":   float(data.mean()),
                "std":    float(data.std()),
                "nonzero_mean": float(nonzero.mean()) if nonzero.size > 0 else 0.0,
                "nonzero_voxels": int((data != 0).sum()),
            }
            if report["intensity_stats"]["max"] > 10000:
                report["warnings"].append(
                    f"Unusually high max intensity: {report['intensity_stats']['max']:.2f}. "
                    "Check MRI scale."
                )
        except Exception as exc:
            report["warnings"].append(f"Could not compute intensity stats: {exc}")

        return report
