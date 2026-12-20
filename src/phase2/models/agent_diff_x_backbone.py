"""
Faithful modular reproduction of the AGENT-DIFF-X Consumer-Adaptive 3D
Diffusion Backbone (Prakash et al., IEEE TCE 2026, Fig. 1 & Table V).

Documented paper-unspecified choices exposed as explicit config parameters:
  - in_channels (C)
  - wmsa_window_size (windowed attention size in dual-path encoder)
  - dropout_p (MC dropout probability inside residual/decoder blocks)
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Standard sinusoidal diffusion timestep embedding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)
        / max(half, 1)
    )
    args = timesteps.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class SEBlock3D(nn.Module):
    """3D Squeeze-and-Excitation channel attention (paper ratio=16)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        scale = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1, 1)
        return x * scale


class WindowedMSA3D(nn.Module):
    """
    Lightweight 3D Windowed Multi-Head Self-Attention pathway.
    Paper Table V / Sec. III-D specifies a W-MSA pathway in the dual-path
    encoder without specifying window size; exposed via `window_size`.
    """

    def __init__(self, channels: int, num_heads: int = 4, window_size: int = 4):
        super().__init__()
        self.window_size = window_size
        # Ensure num_heads divides channels cleanly
        while channels % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        ws = self.window_size
        # Pad spatial dims to multiples of window_size
        pd = (ws - d % ws) % ws
        ph = (ws - h % ws) % ws
        pw = (ws - w % ws) % ws
        if pd or ph or pw:
            x_pad = F.pad(x, (0, pw, 0, ph, 0, pd))
        else:
            x_pad = x
        _, _, dp, hp, wp = x_pad.shape
        nd, nh, nw = dp // ws, hp // ws, wp // ws

        # Partition into non-overlapping 3D windows: (B*nd*nh*nw, ws^3, C)
        win = x_pad.view(b, c, nd, ws, nh, ws, nw, ws)
        win = win.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous()
        win = win.view(b * nd * nh * nw, ws * ws * ws, c)

        win_n = self.norm(win)
        out, _ = self.attn(win_n, win_n, win_n, need_weights=False)
        out = win + out

        out = out.view(b, nd, nh, nw, ws, ws, ws, c)
        out = out.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        out = out.view(b, c, dp, hp, wp)
        if pd or ph or pw:
            out = out[:, :, :d, :h, :w]
        return out


class ResidualConvSE3D(nn.Module):
    """3D Residual Conv + BatchNorm + ReLU + SE block with optional MC dropout."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        se_reduction: int = 16,
        dropout_p: float = 0.1,
        use_wmsa: bool = False,
        wmsa_heads: int = 2,
        wmsa_window_size: int = 4,
    ):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.se = SEBlock3D(out_ch, reduction=se_reduction)
        self.dropout = nn.Dropout3d(p=dropout_p) if dropout_p > 0 else nn.Identity()
        self.skip = (
            nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )
        self.wmsa = (
            WindowedMSA3D(out_ch, num_heads=wmsa_heads, window_size=wmsa_window_size)
            if use_wmsa
            else None
        )
        self.fuse = (
            nn.Conv3d(out_ch * 2, out_ch, kernel_size=1, bias=False)
            if use_wmsa
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.dropout(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        if self.wmsa is not None and self.fuse is not None:
            g = self.wmsa(residual if residual.shape[1] == h.shape[1] else h)
            h = self.fuse(torch.cat([h, g], dim=1))
        return F.relu(h + residual, inplace=True)


class FiLMTimestepMLP(nn.Module):
    """FiLM timestep conditioning MLP (Sec. III-E: 256->512, 128->256, 64->128 with SiLU)."""

    def __init__(self, embed_dim: int, hidden_dim: int, out_dim: int, target_channels: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
            nn.SiLU(),
        )
        self.to_scale_shift = nn.Linear(out_dim, target_channels * 2)

    def forward(self, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = sinusoidal_timestep_embedding(timesteps, self.embed_dim)
        feat = self.mlp(emb)
        scale, shift = self.to_scale_shift(feat).chunk(2, dim=-1)
        return scale[:, :, None, None, None], shift[:, :, None, None, None]


class TransformerBottleneck3D(nn.Module):
    """MHSA + Cross-Attention conditioning + FiLM timestep modulation (Sec. III-E)."""

    def __init__(
        self,
        channels: int,
        context_channels: int,
        num_heads: int,
        film_hidden_dim: int,
        film_out_dim: int,
        dropout_p: float = 0.1,
    ):
        super().__init__()
        while channels % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.norm1 = nn.LayerNorm(channels)
        self.self_attn = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout_p, batch_first=True
        )
        self.norm2 = nn.LayerNorm(channels)
        self.ctx_proj = (
            nn.Linear(context_channels, channels)
            if context_channels != channels
            else nn.Identity()
        )
        self.cross_attn = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout_p, batch_first=True
        )
        self.norm3 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.SiLU(),
            nn.Dropout(dropout_p),
            nn.Linear(channels * 2, channels),
        )
        self.film = FiLMTimestepMLP(
            embed_dim=film_hidden_dim,
            hidden_dim=film_hidden_dim,
            out_dim=film_out_dim,
            target_channels=channels,
        )

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, c, d, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, D*H*W, C)

        t_n = self.norm1(tokens)
        sa_out, _ = self.self_attn(t_n, t_n, t_n, need_weights=False)
        tokens = tokens + sa_out

        # Cross-attention conditioning against input-volume context tokens
        if context is None:
            ctx_tokens = t_n
        else:
            ctx_tokens = self.ctx_proj(context.flatten(2).transpose(1, 2))
        ca_out, _ = self.cross_attn(self.norm2(tokens), ctx_tokens, ctx_tokens, need_weights=False)
        tokens = tokens + ca_out

        tokens = tokens + self.ffn(self.norm3(tokens))
        out = tokens.transpose(1, 2).view(b, c, d, h, w)

        # FiLM diffusion timestep modulation
        scale, shift = self.film(timesteps)
        out = out * (1.0 + scale) + shift
        return out


class AgentDiffXBackbone(nn.Module):
    """
    Consumer-Adaptive 3D Diffusion Backbone matching AGENT-DIFF-X Table V.

    Takes concatenated [noisy_mask y_t, input_mri x] (mask_channels + in_channels)
    and diffusion timestep `t`, predicting noise eps_theta (and mask logits).
    """

    def __init__(
        self,
        in_channels: int = 1,
        mask_channels: int = 1,
        num_classes: int = 2,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        mhsa_heads: int = 4,
        film_hidden_dim: int = 128,
        film_out_dim: int = 256,
        se_reduction: int = 16,
        wmsa_window_size: int = 4,
        dropout_p: float = 0.1,
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        c0, c1, c2, c3 = channels
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.in_channels = in_channels
        self.mask_channels = mask_channels
        self.num_classes = num_classes

        # Dual-path encoder (Table V: Enc-0..3, Down-0..2)
        # W-MSA placed at Enc-2/Enc-3 to avoid quadratic cost at highest resolution
        self.enc0 = ResidualConvSE3D(
            in_channels + mask_channels, c0, se_reduction, dropout_p, use_wmsa=False
        )
        self.down0 = nn.Conv3d(c0, c0, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc1 = ResidualConvSE3D(
            c0, c1, se_reduction, dropout_p, use_wmsa=False
        )
        self.down1 = nn.Conv3d(c1, c1, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = ResidualConvSE3D(
            c1, c2, se_reduction, dropout_p, use_wmsa=True,
            wmsa_heads=max(mhsa_heads // 2, 1), wmsa_window_size=wmsa_window_size,
        )
        self.down2 = nn.Conv3d(c2, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc3 = ResidualConvSE3D(
            c2, c3, se_reduction, dropout_p, use_wmsa=True,
            wmsa_heads=mhsa_heads, wmsa_window_size=wmsa_window_size,
        )

        # Compact context projection for cross-attention conditioning from input MRI x
        self.ctx_encoder = nn.Sequential(
            nn.Conv3d(in_channels, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(c3),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((2, 2, 2)),
        )

        # Transformer bottleneck (MHSA + Cross-Attn + FiLM)
        self.bottleneck = TransformerBottleneck3D(
            channels=c3,
            context_channels=c3,
            num_heads=mhsa_heads,
            film_hidden_dim=film_hidden_dim,
            film_out_dim=film_out_dim,
            dropout_p=dropout_p,
        )

        # Symmetric decoder with skip connections (Table V: Up-3..1, Dec-3..1)
        self.up3 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec3 = ResidualConvSE3D(c2 + c2, c2, se_reduction, dropout_p)
        self.up2 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec2 = ResidualConvSE3D(c1 + c1, c1, se_reduction, dropout_p)
        self.up1 = nn.ConvTranspose3d(c1, c0, kernel_size=2, stride=2)
        self.dec1 = ResidualConvSE3D(c0 + c0, c0, se_reduction, dropout_p)

        # Final 1x1x1 head (Table V: Head Conv3d + Softmax for mask, linear for noise)
        self.noise_head = nn.Conv3d(c0, mask_channels, kernel_size=1)
        self.seg_head = nn.Conv3d(c0, num_classes, kernel_size=1)

    def _run(self, fn, *args):
        if self.use_gradient_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(
        self,
        y_t: torch.Tensor,
        timesteps: torch.Tensor,
        x_mri: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            y_t:       Noisy mask tensor (B, mask_channels, D, H, W).
            timesteps: Integer timesteps tensor (B,).
            x_mri:     Conditioning 3D MRI volume (B, in_channels, D, H, W).

        Returns:
            dict with 'eps' (noise prediction, same shape as y_t) and
            'seg_logits' (B, num_classes, D, H, W).
        """
        inp = torch.cat([y_t, x_mri], dim=1)

        e0 = self._run(self.enc0, inp)
        e1 = self._run(self.enc1, self.down0(e0))
        e2 = self._run(self.enc2, self.down1(e1))
        e3 = self._run(self.enc3, self.down2(e2))

        ctx = self.ctx_encoder(x_mri)
        b = self._run(self.bottleneck, e3, timesteps, ctx)

        d3 = self.up3(b)
        if d3.shape[2:] != e2.shape[2:]:
            d3 = F.interpolate(d3, size=e2.shape[2:], mode="trilinear", align_corners=False)
        d3 = self._run(self.dec3, torch.cat([d3, e2], dim=1))

        d2 = self.up2(d3)
        if d2.shape[2:] != e1.shape[2:]:
            d2 = F.interpolate(d2, size=e1.shape[2:], mode="trilinear", align_corners=False)
        d2 = self._run(self.dec2, torch.cat([d2, e1], dim=1))

        d1 = self.up1(d2)
        if d1.shape[2:] != e0.shape[2:]:
            d1 = F.interpolate(d1, size=e0.shape[2:], mode="trilinear", align_corners=False)
        d1 = self._run(self.dec1, torch.cat([d1, e0], dim=1))

        return {
            "eps": self.noise_head(d1),
            "seg_logits": self.seg_head(d1),
        }

    @classmethod
    def from_config(cls, cfg: dict) -> "AgentDiffXBackbone":
        m = cfg["model"]
        return cls(
            in_channels=m.get("in_channels", 1),
            mask_channels=m.get("mask_channels", 1),
            num_classes=m.get("num_classes", 2),
            channels=tuple(m["channels"]),
            mhsa_heads=m["mhsa_heads"],
            film_hidden_dim=m["film_hidden_dim"],
            film_out_dim=m["film_out_dim"],
            se_reduction=m.get("se_reduction", 16),
            wmsa_window_size=m.get("wmsa_window_size", 4),
            dropout_p=m.get("dropout_p", 0.1),
            use_gradient_checkpointing=m.get("use_gradient_checkpointing", False),
        )
