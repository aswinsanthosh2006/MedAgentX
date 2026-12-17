"""
Metrics Calculator for evaluating segmentation performance.
"""

import numpy as np


class MetricsCalculator:
    """Calculates evaluation metrics between a prediction and ground truth mask."""

    @staticmethod
    def calculate_all(pred_mask: np.ndarray, gt_mask: np.ndarray, voxel_volume_cm3: float = 1.0) -> dict:
        """
        Calculate Dice, IoU, Precision, Recall, and Volume metrics.
        
        Args:
            pred_mask: 3D binary array of predictions.
            gt_mask: 3D binary array of ground truth.
            voxel_volume_cm3: The physical volume of a single voxel in cm^3.
            
        Returns:
            dict containing all computed metrics.
        """
        pred_bin = (pred_mask > 0).astype(bool)
        gt_bin = (gt_mask > 0).astype(bool)

        intersection = np.logical_and(pred_bin, gt_bin).sum()
        pred_sum = pred_bin.sum()
        gt_sum = gt_bin.sum()
        union = pred_sum + gt_sum - intersection

        # Edge cases defined in TECHNICAL_DECISIONS.md
        if gt_sum == 0 and pred_sum == 0:
            dice = 1.0
            iou = 1.0
            precision = 1.0
            recall = 1.0
        elif gt_sum == 0 or pred_sum == 0:
            dice = 0.0
            iou = 0.0
            precision = 0.0 if pred_sum > 0 else 1.0
            recall = 0.0 if gt_sum > 0 else 1.0
        else:
            dice = 2.0 * intersection / (pred_sum + gt_sum)
            iou = intersection / union if union > 0 else 0.0
            precision = intersection / pred_sum
            recall = intersection / gt_sum
            
        true_negative = (np.logical_not(pred_bin) & np.logical_not(gt_bin)).sum()
        false_positive = (pred_bin & np.logical_not(gt_bin)).sum()
        specificity = true_negative / (true_negative + false_positive) if (true_negative + false_positive) > 0 else 1.0
            
        pred_vol = float(pred_sum * voxel_volume_cm3)
        gt_vol = float(gt_sum * voxel_volume_cm3)

        return {
            "dice": float(dice),
            "iou": float(iou),
            "precision": float(precision),
            "recall": float(recall),
            "sensitivity": float(recall),
            "specificity": float(specificity),
            "predicted_volume_cm3": pred_vol,
            "ground_truth_volume_cm3": gt_vol,
            "volume_difference_cm3": pred_vol - gt_vol
        }
