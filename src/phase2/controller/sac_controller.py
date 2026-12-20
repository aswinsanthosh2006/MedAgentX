"""
Consumer-Adaptive Soft Actor-Critic (SAC) Controller
Reproducing AGENT-DIFF-X Eqs. (11)-(16) and Algorithm 2.

Documented unspecified paper details exposed as configurable defaults:
  - hidden_dim=128, lr=3e-4, gamma=0.99, tau=0.005, replay_capacity=50000
  - reward coefficients (alpha, beta, gamma_hd, eta, kappa)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SACState:
    """Eq. (11) MDP state representation."""
    t_norm: float
    seg_summary: float          # phi(y_t): e.g. foreground fraction
    mem_ratio: float            # mem / mem_max
    power_ratio: float          # P_current / P_budget
    u_epi: float
    u_struct: float
    u_bnd: float

    def to_array(self) -> np.ndarray:
        return np.array(
            [
                self.t_norm,
                self.seg_summary,
                self.mem_ratio,
                self.power_ratio,
                self.u_epi,
                self.u_struct,
                self.u_bnd,
            ],
            dtype=np.float32,
        )


def compute_sac_reward(
    delta_dsc: float,
    flops_ratio: float,
    hd95_norm: float,
    u_bnd: float,
    power_penalty: float = 0.0,
    alpha: float = 1.0,
    beta: float = 0.2,
    gamma_hd: float = 0.1,
    eta: float = 0.1,
    kappa: float = 0.2,
) -> float:
    """Eq. (12)-(13) reward balancing clinical quality, FLOPs, HD95, boundary uncertainty, power."""
    return float(
        alpha * delta_dsc
        - beta * flops_ratio
        - gamma_hd * hd95_norm
        - eta * u_bnd
        - kappa * power_penalty
    )


def decode_action(raw_action: np.ndarray, num_rois: int) -> dict:
    """
    Map squashed action vector in [-1, 1]^(3 + num_rois) to paper action space:
      - delta_t in [1, 5]
      - resolution in {64, 128, 256}
      - sampler in {'ddpm', 'ddim'}
      - ROI weights w in [0.1, 2.0]^num_rois
    """
    a = np.clip(raw_action, -1.0, 1.0)
    delta_t = int(np.round(1.0 + (a[0] + 1.0) * 2.0))          # [1, 5]
    res_idx = int(np.clip(np.floor((a[1] + 1.0) * 1.5), 0, 2))
    resolution = (64, 128, 256)[res_idx]
    sampler = "ddpm" if a[2] < 0.0 else "ddim"
    w_raw = a[3 : 3 + num_rois]
    roi_weights = (0.1 + (w_raw + 1.0) * 0.95).astype(np.float32)  # [0.1, 2.0]
    return {
        "delta_t": delta_t,
        "resolution": resolution,
        "sampler": sampler,
        "roi_weights": roi_weights,
    }


class ReplayBuffer:
    """Fixed-size FIFO replay buffer D for Algorithm 2."""

    def __init__(self, capacity: int = 50000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, s, a, r: float, s_next, done: bool) -> None:
        self.buffer.append((s, a, r, s_next, float(done)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_next, d = zip(*batch)
        return (
            torch.tensor(np.array(s), dtype=torch.float32),
            torch.tensor(np.array(a), dtype=torch.float32),
            torch.tensor(np.array(r), dtype=torch.float32).unsqueeze(-1),
            torch.tensor(np.array(s_next), dtype=torch.float32),
            torch.tensor(np.array(d), dtype=torch.float32).unsqueeze(-1),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class GaussianActor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def sample(self, state: torch.Tensor):
        h = self.net(state)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -20.0, 2.0)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        action = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob, torch.tanh(mu)


class QCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action], dim=-1))


class SACController:
    """
    Soft Actor-Critic (Eqs. 14-16) with twin critics, soft target updates,
    and automatic entropy temperature tuning.
    """

    def __init__(
        self,
        state_dim: int = 7,
        num_rois: int = 4,
        hidden_dim: int = 128,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        device: str = "cpu",
    ):
        self.state_dim = state_dim
        self.num_rois = num_rois
        self.action_dim = 3 + num_rois
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        self.actor = GaussianActor(state_dim, self.action_dim, hidden_dim).to(self.device)
        self.q1 = QCritic(state_dim, self.action_dim, hidden_dim).to(self.device)
        self.q2 = QCritic(state_dim, self.action_dim, hidden_dim).to(self.device)
        self.q1_target = QCritic(state_dim, self.action_dim, hidden_dim).to(self.device)
        self.q2_target = QCritic(state_dim, self.action_dim, hidden_dim).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=lr)

        # Auto-tuned temperature alpha (Eq. 16)
        self.target_entropy = -float(self.action_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> tuple[np.ndarray, dict]:
        st = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        act, _, mean_act = self.actor.sample(st)
        raw = (mean_act if deterministic else act).squeeze(0).cpu().numpy()
        return raw, decode_action(raw, self.num_rois)

    def update(self, buffer: ReplayBuffer, batch_size: int = 32) -> dict:
        if len(buffer) < batch_size:
            return {}
        s, a, r, s_next, done = [t.to(self.device) for t in buffer.sample(batch_size)]

        # Eq. (14): Critic loss
        with torch.no_grad():
            a_next, logp_next, _ = self.actor.sample(s_next)
            q_next = torch.min(self.q1_target(s_next, a_next), self.q2_target(s_next, a_next))
            target = r + self.gamma * (1.0 - done) * (q_next - self.alpha.detach() * logp_next)

        q1_loss = F.mse_loss(self.q1(s, a), target)
        q2_loss = F.mse_loss(self.q2(s, a), target)

        self.q1_opt.zero_grad()
        q1_loss.backward()
        self.q1_opt.step()

        self.q2_opt.zero_grad()
        q2_loss.backward()
        self.q2_opt.step()

        # Eq. (15): Policy loss
        a_new, logp_new, _ = self.actor.sample(s)
        q_new = torch.min(self.q1(s, a_new), self.q2(s, a_new))
        actor_loss = (self.alpha.detach() * logp_new - q_new).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # Eq. (16): Temperature loss
        alpha_loss = -(self.log_alpha * (logp_new + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # Soft target updates
        for p, tp in zip(self.q1.parameters(), self.q1_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)
        for p, tp in zip(self.q2.parameters(), self.q2_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)

        return {
            "q1_loss": float(q1_loss.item()),
            "q2_loss": float(q2_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": float(alpha_loss.item()),
            "alpha": float(self.alpha.item()),
        }
