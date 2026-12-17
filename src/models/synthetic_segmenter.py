from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage


class SyntheticSegmenter:
    """Deterministic threshold-based baseline for synthetic MRI software tests."""

    def __init__(self, threshold: float = 300.0, min_size: int = 20):
        self.threshold = float(threshold)
        self.min_size = int(min_size)

    def run(self, input_file, output_file):
        input_file = Path(input_file)
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        image = nib.load(str(input_file))
        data = image.get_fdata(dtype=np.float32)

        if data.ndim != 3:
            raise ValueError(f"Expected a 3D MRI volume; got shape {data.shape}")
        if not np.isfinite(data).all():
            raise ValueError("Input contains NaN or infinite values")

        # The segmentation uses image intensities only, never the ground-truth mask.
        foreground = data > 40.0
        prediction = (data > self.threshold) & foreground

        labels, count = ndimage.label(prediction)
        if count:
            sizes = np.bincount(labels.ravel())
            keep = sizes >= self.min_size
            keep[0] = False
            prediction = keep[labels]

        result = nib.Nifti1Image(
            prediction.astype(np.uint8),
            image.affine,
            image.header.copy(),
        )
        result.set_data_dtype(np.uint8)
        nib.save(result, str(output_file))

        print(f"[SyntheticSegmenter] Threshold: {self.threshold}")
        print(f"[SyntheticSegmenter] Predicted voxels: {int(prediction.sum())}")
        print(f"[SyntheticSegmenter] Saved: {output_file}")
        return prediction
