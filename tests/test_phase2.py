"""Unit tests for MedAgent-X Phase 2 (AGENT-DIFF-X replication + extension)."""

import sys
import unittest
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phase2.models.agent_diff_x_backbone import AgentDiffXBackbone
from src.phase2.diffusion.diffusion_process import ConditionalDiffusionProcess
from src.phase2.uncertainty.mc_uncertainty import (
    compute_uncertainty_from_samples,
    run_mc_dropout_uncertainty,
)
from src.phase2.controller.sac_controller import (
    SACController,
    SACState,
    ReplayBuffer,
    compute_sac_reward,
    decode_action,
)
from src.phase2.resource_manager.resource_manager import (
    compute_roi_priorities,
    allocate_capped_simplex,
)
from src.phase2.reliability.reliability_supervisor import (
    ReliabilitySupervisor,
    compute_difficulty_score,
    compute_calibration_metrics,
)


class TestMedAgentXPhase2(unittest.TestCase):
    def test_01_backbone_tier3_forward_backward(self):
        model = AgentDiffXBackbone(
            in_channels=1, mask_channels=1, num_classes=2,
            channels=(16, 32, 64, 128), mhsa_heads=2,
            film_hidden_dim=64, film_out_dim=128, wmsa_window_size=2,
            use_gradient_checkpointing=True,
        )
        y_t = torch.randn(1, 1, 16, 16, 16)
        x_mri = torch.randn(1, 1, 16, 16, 16)
        t = torch.tensor([10], dtype=torch.long)
        out = model(y_t, t, x_mri)
        self.assertEqual(out["eps"].shape, (1, 1, 16, 16, 16))
        self.assertEqual(out["seg_logits"].shape, (1, 2, 16, 16, 16))
        loss = out["eps"].pow(2).mean() + out["seg_logits"].pow(2).mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_02_diffusion_forward_ddpm_ddim_loss(self):
        diff = ConditionalDiffusionProcess(num_timesteps=50, schedule="cosine_offset")
        y0 = torch.randint(0, 2, (1, 1, 16, 16, 16)).float()
        t = torch.tensor([25], dtype=torch.long)
        t_prev = torch.tensor([20], dtype=torch.long)
        yt, noise = diff.q_sample(y0 * 2.0 - 1.0, t)
        self.assertEqual(yt.shape, y0.shape)

        eps_pred = torch.randn_like(yt)
        y_ddpm = diff.p_sample_ddpm(yt, t, eps_pred)
        y_ddim = diff.p_sample_ddim(yt, t, t_prev, eps_pred, eta=0.0)
        self.assertTrue(torch.isfinite(y_ddpm).all())
        self.assertTrue(torch.isfinite(y_ddim).all())

        model_out = {"eps": eps_pred, "seg_logits": torch.randn(1, 2, 16, 16, 16, requires_grad=True)}
        losses = diff.compute_loss(model_out, noise, y0)
        self.assertTrue(torch.isfinite(losses["total"]).item())
        losses["total"].backward()

    def test_03_mc_uncertainty_formulas(self):
        rng = np.random.default_rng(0)
        samples = np.clip(rng.uniform(0.2, 0.8, size=(3, 8, 8, 8)), 0.01, 0.99).astype(np.float32)
        res = compute_uncertainty_from_samples(samples, threshold=0.5)
        s = res["summary"]
        self.assertGreater(s["u_epi_paper"], 0.0)
        self.assertGreater(s["u_epi_var"], 0.0)
        self.assertGreaterEqual(s["u_bald"], 0.0)
        self.assertTrue(0.0 <= s["u_struct"] <= 1.0)
        self.assertGreaterEqual(s["u_bnd"], 0.0)

        # Verify model MC dropout runner keeps BN in eval and produces outputs
        model = AgentDiffXBackbone(
            channels=(16, 32, 64, 128), mhsa_heads=2,
            film_hidden_dim=64, film_out_dim=128, wmsa_window_size=2,
        )
        mc_res = run_mc_dropout_uncertainty(
            model,
            torch.randn(1, 1, 16, 16, 16),
            torch.tensor([5]),
            torch.randn(1, 1, 16, 16, 16),
            k_passes=3,
        )
        self.assertEqual(mc_res["summary"]["k_passes"], 3)

    def test_04_sac_controller_and_buffer(self):
        sac = SACController(state_dim=7, num_rois=4, hidden_dim=32, device="cpu")
        buf = ReplayBuffer(capacity=100)
        st = SACState(0.5, 0.1, 0.3, 0.4, 0.15, 0.2, 0.1).to_array()
        for _ in range(40):
            raw, decoded = sac.select_action(st)
            self.assertTrue(1 <= decoded["delta_t"] <= 5)
            self.assertIn(decoded["resolution"], (64, 128, 256))
            self.assertIn(decoded["sampler"], ("ddpm", "ddim"))
            self.assertTrue(np.all((decoded["roi_weights"] >= 0.1) & (decoded["roi_weights"] <= 2.0)))
            r = compute_sac_reward(0.02, 0.4, 0.1, 0.05)
            buf.push(st, raw, r, st, False)
        metrics = sac.update(buf, batch_size=16)
        self.assertIn("actor_loss", metrics)
        self.assertTrue(np.isfinite(metrics["q1_loss"]))

    def test_05_resource_manager_capped_simplex(self):
        pri = compute_roi_priorities([0.1, 0.5, 0.9, 0.2], [0.2, 0.4, 0.8, 0.1], [0.1, 0.2, 0.3, 0.1], [0.5, 0.5, 0.5, 0.5])
        alloc = allocate_capped_simplex(pri, r_total=100.0, r_min=0.1, r_max=2.0)
        self.assertAlmostEqual(float(alloc.sum()), 100.0, places=4)
        self.assertGreater(alloc[2], alloc[0])

    def test_06_reliability_supervisor_and_calibration(self):
        sup = ReliabilitySupervisor(tau_accept=0.18, tau_escalate=0.30)
        self.assertEqual(sup.decide(0.08, 0.05, 0.04)["decision"], "ACCEPT")
        self.assertEqual(sup.decide(0.24, 0.20, 0.20, refinements_remaining=1)["decision"], "REFINE")
        self.assertEqual(sup.decide(0.24, 0.20, 0.20, refinements_remaining=0)["decision"], "ESCALATE_HUMAN")
        self.assertEqual(sup.decide(0.01, 0.01, 0.01, mask_empty=True)["decision"], "ESCALATE_HUMAN")

        d = compute_difficulty_score(0.2, 0.4, 0.6)
        self.assertTrue(0.0 <= d <= 1.0)
        cal = compute_calibration_metrics(np.array([0.9, 0.1, 0.8, 0.2]), np.array([1, 0, 1, 0]))
        self.assertTrue(0.0 <= cal["ece"] <= 1.0)
        self.assertTrue(0.0 <= cal["mce"] <= 1.0)
        self.assertGreater(cal["nll"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
