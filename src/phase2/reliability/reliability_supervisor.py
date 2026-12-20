"""
NOVEL PHASE 2 EXTENSION (Strictly Separated from Faithful Paper Replication):
Reliability-Aware Multi-Signal Difficulty Estimator, 3-Way Decision Supervisor
(ACCEPT / REFINE / ESCALATE_HUMAN), and Calibration Metrics (ECE, MCE, NLL, Brier).
"""

from __future__ import annotations

import numpy as np


def compute_difficulty_score(
    entropy_norm: float,
    uncertainty: float,
    boundary_ambiguity: float,
    w1: float = 0.4,
    w2: float = 0.35,
    w3: float = 0.25,
) -> float:
    """
    Proposed multi-signal difficulty score:
        D(x) = w1 * H(x) + w2 * U(x) + w3 * B(x)
    Weights must be validated/learned on a held-out calibration split (not test data).
    """
    w_sum = w1 + w2 + w3
    if w_sum <= 0:
        raise ValueError("Difficulty weights must sum to a positive value.")
    return float((w1 * entropy_norm + w2 * uncertainty + w3 * boundary_ambiguity) / w_sum)


class ReliabilitySupervisor:
    """
    3-way selective-prediction supervisor:
      - 'ACCEPT':         Prediction reliable under current compute tier.
      - 'REFINE':         Allocate additional regional refinement / ensemble steps.
      - 'ESCALATE_HUMAN': Abstain from autonomous acceptance; route to clinician.
    """

    def __init__(
        self,
        tau_accept: float = 0.18,
        tau_escalate: float = 0.30,
        weights: tuple[float, float, float] = (0.4, 0.35, 0.25),
    ):
        if not (0.0 <= tau_accept < tau_escalate):
            raise ValueError("Must satisfy 0 <= tau_accept < tau_escalate.")
        self.tau_accept = float(tau_accept)
        self.tau_escalate = float(tau_escalate)
        self.weights = weights

    def decide(
        self,
        entropy_norm: float,
        uncertainty: float,
        boundary_ambiguity: float,
        refinements_remaining: int = 1,
        mask_empty: bool = False,
    ) -> dict:
        if mask_empty:
            return {
                "decision": "ESCALATE_HUMAN",
                "difficulty_score": 1.0,
                "reason": "Predicted tumor mask is empty.",
            }

        score = compute_difficulty_score(
            entropy_norm, uncertainty, boundary_ambiguity, *self.weights
        )
        if score <= self.tau_accept:
            return {
                "decision": "ACCEPT",
                "difficulty_score": score,
                "reason": f"D={score:.4f} <= tau_accept={self.tau_accept:.4f}",
            }
        if score <= self.tau_escalate and refinements_remaining > 0:
            return {
                "decision": "REFINE",
                "difficulty_score": score,
                "reason": f"tau_accept < D={score:.4f} <= tau_escalate; refinement available",
            }
        return {
            "decision": "ESCALATE_HUMAN",
            "difficulty_score": score,
            "reason": f"D={score:.4f} exceeds safe autonomous threshold (refinements_remaining={refinements_remaining})",
        }


def compute_calibration_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
    eps: float = 1e-7,
) -> dict:
    """Compute ECE, MCE, NLL, and Brier score for binary probability predictions."""
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), eps, 1.0 - eps)
    y = np.asarray(targets, dtype=np.float64).ravel()
    conf = np.maximum(p, 1.0 - p)
    pred = (p >= 0.5).astype(np.float64)
    acc = (pred == y).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    n = len(p)
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if np.any(mask):
            gap = abs(float(acc[mask].mean() - conf[mask].mean()))
            ece += (mask.sum() / n) * gap
            mce = max(mce, gap)

    nll = float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean())
    brier = float(((p - y) ** 2).mean())
    return {
        "ece": float(ece),
        "mce": float(mce),
        "nll": nll,
        "brier": brier,
        "n_bins": int(n_bins),
    }
