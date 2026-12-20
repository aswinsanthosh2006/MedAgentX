"""
Conditional Diffusion Segmentation Process reproducing AGENT-DIFF-X Eqs. (1)-(6).

Documented note on Eq. (6):
  Paper Eq. (4)-(5) train epsilon-prediction (eps_theta), while Eq. (6) writes a
  deterministic DDIM update in terms of velocity v_hat. Here we derive x_0_hat
  directly from eps_theta via standard DDPM/DDIM inversion and keep the update
  mathematically self-consistent.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_cosine_schedule(num_timesteps: int, mode: str = "cosine_offset", s: float = 0.008):
    """
    Create alpha_bar_t, alpha_t, beta_t tensors.
    - 'cosine_paper_raw': cos^2((pi/2) * (t/T)) directly as written in paper Sec. III-G.
    - 'cosine_offset': Nichol & Dhariwal (2021) offset cosine schedule (numerically safer).
    """
    steps = torch.linspace(0, num_timesteps, num_timesteps + 1, dtype=torch.float64)
    if mode == "cosine_paper_raw":
        alpha_bar = torch.cos((math.pi / 2.0) * (steps / num_timesteps)) ** 2
    elif mode == "cosine_offset":
        alpha_bar = torch.cos(((steps / num_timesteps) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
    else:
        raise ValueError(f"Unknown cosine schedule mode: {mode!r}")

    alpha_bar = alpha_bar / alpha_bar[0]
    betas = 1.0 - (alpha_bar[1:] / alpha_bar[:-1])
    betas = torch.clamp(betas, min=1e-5, max=0.999).float()
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    return betas, alphas, alpha_bars


class ConditionalDiffusionProcess(nn.Module):
    """Forward noising, DDPM/DDIM reverse sampling, and Eq. (5) composite loss."""

    def __init__(
        self,
        num_timesteps: int = 200,
        schedule: str = "cosine_offset",
        lambda_seg: float = 1.0,
        lambda_ce: float = 0.1,
    ):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.lambda_seg = lambda_seg
        self.lambda_ce = lambda_ce

        betas, alphas, alpha_bars = make_cosine_schedule(num_timesteps, mode=schedule)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        alpha_bars_prev = F.pad(alpha_bars[:-1], (1, 0), value=1.0)
        self.register_buffer("alpha_bars_prev", alpha_bars_prev)

        # Posterior variance beta_tilde_t for Eq. (3)
        posterior_var = betas * (1.0 - alpha_bars_prev) / torch.clamp(1.0 - alpha_bars, min=1e-8)
        self.register_buffer("posterior_var", posterior_var)

    def q_sample(
        self, y0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Closed-form forward noising q(y_t | y_0), Eq. (2)."""
        if noise is None:
            noise = torch.randn_like(y0)
        ab = self.alpha_bars[t].view(-1, 1, 1, 1, 1)
        yt = torch.sqrt(ab) * y0 + torch.sqrt(1.0 - ab) * noise
        return yt, noise

    def predict_y0_from_eps(
        self, yt: torch.Tensor, t: torch.Tensor, eps_pred: torch.Tensor
    ) -> torch.Tensor:
        ab = self.alpha_bars[t].view(-1, 1, 1, 1, 1)
        y0_hat = (yt - torch.sqrt(1.0 - ab) * eps_pred) / torch.sqrt(torch.clamp(ab, min=1e-8))
        return torch.clamp(y0_hat, -1.0, 1.0)

    def p_sample_ddpm(
        self, yt: torch.Tensor, t: torch.Tensor, eps_pred: torch.Tensor
    ) -> torch.Tensor:
        """One reverse DDPM step following Eqs. (3)-(4)."""
        alpha_t = self.alphas[t].view(-1, 1, 1, 1, 1)
        beta_t = self.betas[t].view(-1, 1, 1, 1, 1)
        ab_t = self.alpha_bars[t].view(-1, 1, 1, 1, 1)
        mean = (1.0 / torch.sqrt(alpha_t)) * (
            yt - (beta_t / torch.sqrt(torch.clamp(1.0 - ab_t, min=1e-8))) * eps_pred
        )
        var = self.posterior_var[t].view(-1, 1, 1, 1, 1)
        noise = torch.randn_like(yt)
        nonzero_mask = (t > 0).float().view(-1, 1, 1, 1, 1)
        return mean + nonzero_mask * torch.sqrt(torch.clamp(var, min=1e-8)) * noise

    def p_sample_ddim(
        self,
        yt: torch.Tensor,
        t: torch.Tensor,
        t_prev: torch.Tensor,
        eps_pred: torch.Tensor,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """Deterministic DDIM step (eta=0) corresponding to Eq. (6)."""
        y0_hat = self.predict_y0_from_eps(yt, t, eps_pred)
        ab_prev = torch.where(
            t_prev >= 0,
            self.alpha_bars[torch.clamp(t_prev, min=0)],
            torch.ones_like(self.alpha_bars[0]).expand_as(t_prev).float(),
        ).view(-1, 1, 1, 1, 1)
        ab_t = self.alpha_bars[t].view(-1, 1, 1, 1, 1)

        sigma = (
            eta
            * torch.sqrt(
                torch.clamp((1.0 - ab_prev) / (1.0 - ab_t), min=0.0)
                * torch.clamp(1.0 - ab_t / ab_prev, min=0.0)
            )
        )
        dir_xt = torch.sqrt(torch.clamp(1.0 - ab_prev - sigma ** 2, min=0.0)) * eps_pred
        y_prev = torch.sqrt(ab_prev) * y0_hat + dir_xt
        if eta > 0:
            y_prev = y_prev + sigma * torch.randn_like(yt)
        return y_prev

    def compute_loss(
        self,
        model_out: dict[str, torch.Tensor],
        target_noise: torch.Tensor,
        y0_binary: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
        smooth: float = 1e-5,
    ) -> dict[str, torch.Tensor]:
        """
        Composite objective L_diff (Eq. 5):
            w_t * ||eps - eps_theta||^2 + lambda_seg * (1 - DSC) + lambda_ce * CE
        """
        eps_pred = model_out["eps"]
        seg_logits = model_out["seg_logits"]

        mse_per_sample = F.mse_loss(eps_pred, target_noise, reduction="none").mean(dim=(1, 2, 3, 4))
        if sample_weights is not None:
            noise_loss = (mse_per_sample * sample_weights).mean()
        else:
            noise_loss = mse_per_sample.mean()

        # Soft Dice loss on foreground probability channel 1
        probs = F.softmax(seg_logits.float(), dim=1)[:, 1:2]
        gt = y0_binary.float()
        if gt.ndim == 4:
            gt = gt.unsqueeze(1)
        inter = (probs * gt).sum(dim=(1, 2, 3, 4))
        denom = probs.sum(dim=(1, 2, 3, 4)) + gt.sum(dim=(1, 2, 3, 4))
        dice = (2.0 * inter + smooth) / (denom + smooth)
        dice_loss = (1.0 - dice).mean()

        ce_loss = F.cross_entropy(seg_logits.float(), gt.squeeze(1).long())
        total = noise_loss + self.lambda_seg * dice_loss + self.lambda_ce * ce_loss

        return {
            "total": total,
            "noise_mse": noise_loss.detach(),
            "dice_loss": dice_loss.detach(),
            "ce_loss": ce_loss.detach(),
            "soft_dice": dice.mean().detach(),
        }
