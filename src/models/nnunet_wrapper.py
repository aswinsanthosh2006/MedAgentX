"""
nnU-Net Model Wrapper for MedAgent-X inference on RTX 3050.
"""

import gc
from pathlib import Path


class NnUnetSegmenter:
    """
    Wraps the official nnunetv2 inference API to execute predictions
    with GPU VRAM limits in mind.

    Two inference methods are available:
      run()                   — saves hard labelmap only (fast, compact).
      run_with_probabilities() — saves labelmap + softmax .npz for
                                  downstream uncertainty estimation.
    """

    def __init__(self, model_dir: str | Path, fold: int | str = "all",
                 tile_step_size: float = 0.75, use_tta: bool = False):
        """
        Args:
            model_dir:      Path to the nnU-Net checkpoint folder
                            (e.g. models/nnunet/full_image_dce_mri_tumor_segmentation).
            fold:           'all' for ensemble inference over all 5 folds, or an
                            integer 0-4 for a single fold.
            tile_step_size: Sliding-window step size (e.g. 0.75 or 0.5).
            use_tta:        Enable test-time mirroring augmentation.
        """
        self.model_dir = Path(model_dir)
        self.fold = (
            (fold,)
            if isinstance(fold, int)
            else (0, 1, 2, 3, 4)
            if fold == "all"
            else fold
        )
        self.tile_step_size = float(tile_step_size)
        self.use_tta = bool(use_tta)
        self.predictor = None

    # ── Internal helper ────────────────────────────────────────────────────────

    def _build_predictor(self, device):
        """Construct and initialise the nnUNetPredictor on the given device."""
        try:
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        except ImportError:
            raise ImportError(
                "nnunetv2 is not installed or not importable. Cannot run inference."
            )

        predictor = nnUNetPredictor(
            tile_step_size=self.tile_step_size,
            use_gaussian=True,
            use_mirroring=self.use_tta,
            device=device,
            verbose=False,
            verbose_preprocessing=False,
        )
        print(f"[Model] Initializing from {self.model_dir} (Folds: {self.fold})")
        predictor.initialize_from_trained_model_folder(
            str(self.model_dir),
            use_folds=self.fold,
            checkpoint_name="checkpoint_final.pth",
        )
        return predictor

    def _get_device(self, fallback_to_cpu: bool):
        """Return the appropriate torch device and clear the CUDA cache."""
        import torch
        device = (
            torch.device("cpu")
            if fallback_to_cpu or not torch.cuda.is_available()
            else torch.device("cuda")
        )
        print(f"[Model] Using device: {device}")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            gc.collect()
        return device

    def _cleanup(self, device):
        """Release predictor and free GPU memory."""
        del self.predictor
        self.predictor = None
        try:
            import torch
            if device.type == "cuda":
                torch.cuda.empty_cache()
                gc.collect()
        except Exception:
            pass

    # ── Public inference methods ───────────────────────────────────────────────

    def run(self, input_file: str | Path, output_file: str | Path,
            fallback_to_cpu: bool = False):
        """
        Runs inference and saves only the hard binary labelmap.

        Args:
            input_file:      Path to input .nii.gz (must end in _0000.nii.gz
                             for single-channel models).
            output_file:     Destination .nii.gz path for the predicted mask.
            fallback_to_cpu: Force CPU execution even if a GPU is available.
        """
        import torch  # noqa: F401  (needed for _get_device)

        device = self._get_device(fallback_to_cpu)
        self.predictor = self._build_predictor(device)

        Path(output_file).parent.mkdir(parents=True, exist_ok=True)

        print(f"[Model] Starting prediction for {input_file}")
        self.predictor.predict_from_files(
            [[str(input_file)]],
            [str(output_file)],
            save_probabilities=False,
            overwrite=True,
            num_processes_preprocessing=1,
            num_processes_segmentation_export=1,
            folder_with_segs_from_prev_stage=None,
            num_parts=1,
            part_id=0,
        )
        print(f"[Model] Saved prediction to {output_file}")
        self._cleanup(device)

    def run_with_probabilities(
        self,
        input_file: str | Path,
        output_dir: str | Path,
        fallback_to_cpu: bool = False,
    ) -> dict:
        """
        Runs inference and saves both the hard labelmap and the softmax
        probability array (.npz) for downstream uncertainty estimation.

        nnU-Net writes two files when save_probabilities=True:
            <output_dir>/<case_id>.nii.gz  — hard labelmap
            <output_dir>/<case_id>.npz     — softmax probabilities,
                                             shape (C, D, H, W), dtype float32

        Args:
            input_file:      Path to input .nii.gz.
            output_dir:      Directory into which nnU-Net writes its outputs.
                             The case ID is derived from the filename stem.
            fallback_to_cpu: Force CPU execution even if a GPU is available.

        Returns:
            dict with keys:
                labelmap_path   (Path)  — predicted mask
                probabilities_path (Path | None) — .npz path, or None if not found
        """
        import torch  # noqa: F401

        input_file = Path(input_file)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Derive the case ID that nnU-Net will use as the output stem.
        # nnU-Net strips the channel suffix (_0000) to form the case ID.
        stem = input_file.name
        for suffix in (".nii.gz", ".nii"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        # Remove trailing _0000 channel identifier if present
        if stem.endswith("_0000"):
            stem = stem[:-5]

        device = self._get_device(fallback_to_cpu)
        self.predictor = self._build_predictor(device)

        print(f"[Model] Starting prediction (with probabilities) for {input_file}")
        self.predictor.predict_from_files(
            [[str(input_file)]],
            str(output_dir),            # plain string dir path — required by nnU-Net v2
            save_probabilities=True,    # writes <stem>.nii.gz + <stem>.npz
            overwrite=True,
            num_processes_preprocessing=1,
            num_processes_segmentation_export=1,
            folder_with_segs_from_prev_stage=None,
            num_parts=1,
            part_id=0,
        )

        # Diagnostic: show what nnU-Net actually wrote so mismatches are visible
        written = sorted(output_dir.iterdir()) if output_dir.exists() else []
        print(f"[Model] Files written to {output_dir}: {[f.name for f in written]}")

        # nnU-Net derives the case stem by stripping _0000 and .nii.gz.
        # If our stem guess is wrong, search the directory for the .nii.gz.
        labelmap_path = output_dir / f"{stem}.nii.gz"
        probabilities_path = output_dir / f"{stem}.npz"

        if not labelmap_path.exists():
            # Fallback: take the first .nii.gz found in the output directory
            candidates = list(output_dir.glob("*.nii.gz"))
            if candidates:
                labelmap_path = candidates[0]
                stem_actual = labelmap_path.stem.replace(".nii", "")
                probabilities_path = output_dir / f"{stem_actual}.npz"
                print(f"[Model] Stem correction: expected '{stem}', found '{stem_actual}'")
            else:
                print(f"[Model] WARNING: No .nii.gz found in {output_dir}")

        if not probabilities_path.exists():
            print(f"[Model] WARNING: Probability file not found at {probabilities_path}")
            probabilities_path = None

        print(f"[Model] Labelmap: {labelmap_path}")
        print(f"[Model] Probabilities: {probabilities_path}")

        self._cleanup(device)

        return {
            "labelmap_path": labelmap_path,
            "probabilities_path": probabilities_path,
        }
