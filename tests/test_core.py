import unittest
import sys
import tempfile
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import nibabel as nib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing.quality_checker import QualityChecker
from src.preprocessing.normalizer import Normalizer
from src.evaluation.metrics_calculator import MetricsCalculator
from src.io.nifti_handler import NiftiHandler
from src.models.synthetic_segmenter import SyntheticSegmenter
from tests.create_synthetic_mri import generate_synthetic_data

class TestMedAgentXCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.temp_path = Path(cls.temp_dir.name)
        generate_synthetic_data(output_dir=cls.temp_path)
        cls.mri_path = cls.temp_path / "synthetic_mri.nii.gz"
        cls.gt_path = cls.temp_path / "synthetic_gt.nii.gz"
        
        # Load the generated synthetic data
        cls.data, cls.affine, cls.spacing = NiftiHandler.load(cls.mri_path)
        cls.gt_data, _, _ = NiftiHandler.load(cls.gt_path)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_01_synthetic_mri_generation(self):
        self.assertTrue(self.mri_path.exists())
        self.assertTrue(self.gt_path.exists())
        self.assertEqual(self.data.shape, (128, 128, 64))

    def test_02_nifti_loading_and_saving(self):
        out_path = self.temp_path / "saved.nii.gz"
        NiftiHandler.save(self.data, self.affine, out_path)
        self.assertTrue(out_path.exists())
        loaded_data, loaded_affine, loaded_spacing = NiftiHandler.load(out_path)
        self.assertTrue(np.allclose(self.data, loaded_data))
        self.assertTrue(np.allclose(self.affine, loaded_affine))

    def test_03_shape_preservation(self):
        loaded_data, _, _ = NiftiHandler.load(self.mri_path)
        self.assertEqual(self.data.shape, loaded_data.shape)

    def test_04_affine_preservation(self):
        _, loaded_affine, _ = NiftiHandler.load(self.mri_path)
        self.assertTrue(np.allclose(self.affine, loaded_affine))

    def test_05_voxel_spacing_preservation(self):
        _, _, loaded_spacing = NiftiHandler.load(self.mri_path)
        self.assertEqual(self.spacing, loaded_spacing)

    def test_06_qa_success(self):
        report = QualityChecker.check_volume(self.data, self.spacing, str(self.mri_path))
        self.assertEqual(report["status"], "PASS")

    def test_07_qa_empty_data(self):
        empty_data = np.zeros_like(self.data)
        report = QualityChecker.check_volume(empty_data, self.spacing, "empty.nii.gz")
        self.assertEqual(report["status"], "FAIL")
        self.assertTrue(any("empty" in e.lower() for e in report["errors"]))

    def test_08_qa_nan_inf(self):
        bad_data = self.data.copy()
        bad_data[0, 0, 0] = np.nan
        report = QualityChecker.check_volume(bad_data, self.spacing, "nan.nii.gz")
        self.assertEqual(report["status"], "FAIL")
        self.assertTrue(any("nan" in e.lower() for e in report["errors"]))

    def test_09_qa_invalid_spacing(self):
        bad_spacing = (1.0, -1.0, 1.5)
        report = QualityChecker.check_volume(self.data, bad_spacing, "bad_spacing.nii.gz")
        self.assertEqual(report["status"], "FAIL")
        self.assertTrue(any("positive" in e.lower() for e in report["errors"]))
        
    def test_10_normalization_nonconstant_foreground(self):
        norm = Normalizer.normalize(self.data)
        mask = self.data > 0
        self.assertAlmostEqual(np.mean(norm[mask]), 0.0, places=5)
        self.assertAlmostEqual(np.std(norm[mask]), 1.0, places=5)

    def test_11_zero_variance_normalization(self):
        flat_data = np.zeros_like(self.data)
        flat_data[10:20, 10:20, 10:20] = 5.0
        norm = Normalizer.normalize(flat_data)
        self.assertTrue(np.allclose(flat_data, norm))

    def test_12_input_array_immutability(self):
        original = self.data.copy()
        Normalizer.normalize(self.data)
        self.assertTrue(np.allclose(self.data, original))

    def test_13_synthetic_segmentation(self):
        out_pred = self.temp_path / "pred.nii.gz"
        seg = SyntheticSegmenter(threshold=300.0, min_size=20)
        pred = seg.run(self.mri_path, out_pred)
        metrics = MetricsCalculator.calculate_all(pred, self.gt_data)
        self.assertGreaterEqual(metrics["dice"], 0.99)
        self.assertGreaterEqual(metrics["iou"], 0.99)

    def test_14_empty_prediction_metrics(self):
        empty_pred = np.zeros_like(self.gt_data)
        metrics = MetricsCalculator.calculate_all(empty_pred, self.gt_data)
        self.assertEqual(metrics["dice"], 0.0)
        self.assertEqual(metrics["iou"], 0.0)

    def test_15_empty_reference_metrics(self):
        empty_gt = np.zeros_like(self.gt_data)
        pred = (self.data > 300.0).astype(np.uint8)
        metrics = MetricsCalculator.calculate_all(pred, empty_gt)
        self.assertEqual(metrics["dice"], 0.0)
        self.assertEqual(metrics["iou"], 0.0)

    def test_16_perfect_overlap_metrics(self):
        metrics = MetricsCalculator.calculate_all(self.gt_data, self.gt_data)
        self.assertEqual(metrics["dice"], 1.0)
        self.assertEqual(metrics["iou"], 1.0)

    def test_17_complete_miss_metrics(self):
        shifted_pred = np.zeros_like(self.gt_data)
        shifted_pred[0:10, 0:10, 0:10] = 1 # Far from center
        metrics = MetricsCalculator.calculate_all(shifted_pred, self.gt_data)
        self.assertEqual(metrics["dice"], 0.0)
        self.assertEqual(metrics["iou"], 0.0)

    def test_21_json_report_serialization(self):
        metrics = MetricsCalculator.calculate_all(self.gt_data, self.gt_data)
        try:
            dumped = json.dumps(metrics, default=lambda x: x.item() if hasattr(x, "item") else str(x))
            self.assertTrue("dice" in dumped)
        except Exception as e:
            self.fail(f"JSON serialization failed: {e}")

    def test_25_pipeline_execution_without_pytorch(self):
        # We ensure PyTorch is not loaded by checking sys.modules in a subprocess
        script = "import sys; import src.models.synthetic_segmenter; sys.exit(0 if 'torch' not in sys.modules else 1)"
        python_exe = sys.executable
        result = subprocess.run([python_exe, "-c", script], cwd=str(ROOT))
        self.assertEqual(result.returncode, 0, "PyTorch should not be imported by synthetic_segmenter!")

if __name__ == '__main__':
    unittest.main(verbosity=2)
