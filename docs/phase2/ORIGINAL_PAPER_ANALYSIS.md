# Original Paper Analysis — AGENT-DIFF-X

> **Authoritative Source:** P. Suman Prakash, Patike Kiran Rao, Subbareddy Meruva, Oumaima Saidani, Thippa Reddy Gadekallu, Asma Alshuhail, and Ali Algarni, *"AGENT-DIFF-X: A Consumer-Adaptive Agentic Framework for Efficient and Explainable 3-D Breast Tumor Segmentation on Edge Devices,"* **IEEE Transactions on Consumer Electronics**, Vol. 72, No. 2, pp. 4623–4631, May 2026.  
> **DOI:** `10.1109/TCE.2026.3679956`  
> **Dates:** Received 4 Feb 2026 | Accepted 10 Mar 2026 | Published 2 Apr 2026  
> **Local PDF:** `AGENT-DIFF-X_A_Consumer-Adaptive_Agentic_Framework_for_Efficient_and_Explainable_3-D_Breast_Tumor_Segmentation_on_Edge_Devices.pdf` (9 pages)

---

## 1. Architecture Summary (Figure 1 & Table V)

Figure 1 connects four core modules in a closed feedback loop:
1. **Dual-Path 3D Encoder** (`Enc-0..3`, `Down-0..2`): Combines 3D convolutions with Squeeze-and-Excitation (SE, ratio 16), BatchNorm, ReLU, residual connections, strided `Conv3d` downsampling, and a Windowed Multi-Head Self-Attention (W-MSA) pathway.
2. **Transformer Bottleneck**: MHSA (`8 / 4 / 2` heads for Tiers `1 / 2 / 3`) + Cross-Attention conditioning + FiLM timestep modulation (`MLP` with SiLU: `256->512`, `128->256`, `64->128`).
3. **Symmetric Skip-Connection Decoder & Diffusion Head**: `ConvTranspose3d` + skip concatenation + SE refinement blocks + optional gradient checkpointing (Tier 3) + `1x1x1 Conv3d` + Softmax (`2` channels).
4. **Control Feedback Loop**: Uncertainty Maps (`U_epi`, `U_ele`/entropy, `U_struct`, `U_bnd`) + XAI (`Grad-CAM`, `LRP`, `SHAP`) feed into the **SAC Policy** ($\pi_\phi$) and **Dynamic Resource Manager** (capped-simplex allocation).

### Table V — Tier Specifications (Verified Directly from PDF Page 4)

| Stage / Spec | Tier 1 (RTX 3090/4090) | Tier 2 (RTX 3060 / T4) | Tier 3 (CPU / Mobile NPU) |
| :--- | :--- | :--- | :--- |
| Input | `(128^3, C)` | `(64^3, C)` | `(32^3, C)` |
| Channels (`Enc-0..3`) | `[64, 128, 256, 512]` | `[32, 64, 128, 256]` | `[16, 32, 64, 128]` |
| Bottleneck | `(16^3, 512)` | `(8^3, 256)` | `(4^3, 128)` |
| Parameters (reported) | `7.8M` | `2.1M` | `0.6M` |
| Peak Memory (reported) | `4.2 GB` | `1.8 GB` | `0.8 GB` |
| Diffusion Steps | `1000` (DDPM) | `200` (DDIM) | `50` (DDIM) |
| MHSA Heads | `8` | `4` | `2` |
| FiLM MLP | `256 -> 512` | `128 -> 256` | `64 -> 128` |
| Latency Target | `<2 s` | `<3 s` | `<5 s` |
| Power Budget | `300 W` | `75 W` | `<10 W` |

---

## 2. Exact Mathematical Formulation (Equations 1–19)

- **Forward Diffusion (Eqs. 1–2):**
  $$q(y_t \mid y_{t-1}) = \mathcal{N}(\sqrt{\alpha_t} y_{t-1}, (1-\alpha_t)\mathbf{I}), \quad q(y_t \mid y_0) = \mathcal{N}(\sqrt{\bar{\alpha}_t} y_0, (1-\bar{\alpha}_t)\mathbf{I})$$
  with cosine schedule $\bar{\alpha}_t = \cos^2(\frac{\pi}{2}\frac{t}{T})$ and $\beta_t = 1 - \alpha_t$, $\bar{\alpha}_t = \prod_{i=1}^t \alpha_i$.
- **Reverse Denoising & Training Loss (Eqs. 3–6):**
  $$\tilde{\mu}_\theta(y_t, t, x) = \frac{1}{\sqrt{\alpha_t}}\left(y_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon_\theta(y_t, t, x)\right)$$
  $$\mathcal{L}_{\text{diff}} = \mathbb{E}_{t,y_0,\epsilon}\left[w_t \|\epsilon - \epsilon_\theta(y_t, t, x)\|_2^2 + \lambda_{\text{seg}}(1 - \text{DSC}(\hat{y}_0, y_0)) + \lambda_{\text{ce}}\text{CE}(\hat{y}_0, y_0)\right]$$
  Table VI sets $\lambda_{\text{seg}} = 1.0$, $\lambda_{\text{ce}} = 0.1$. DDIM update (Eq. 6) uses $y_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\hat{y}_0 + \sqrt{1-\bar{\alpha}_{t-1}}\hat{v}$.
- **Multi-Scale Uncertainty (Eqs. 7–10, MC Dropout $K = 8/5/3$):**
  - Eq. (7): $U_{\text{epi}}(x) = \frac{1}{K}\sum_{k=1}^K p_k(x)(1 - p_k(x))$
  - Eq. (8): $H(x) = -\sum_{c \in \{0,1\}} \bar{p}_c(x)\log \bar{p}_c(x)$
  - Eq. (9): $U_{\text{struct}} = 1 - \frac{2}{K(K-1)}\sum_{i<j}\text{DSC}(\hat{y}_0^{(i)}, \hat{y}_0^{(j)})$
  - Eq. (10): $U_{\text{bnd}} = \sigma(\{d_{\text{surf}}(\hat{y}_0^{(k)})\}_{k=1}^K)$
- **SAC Controller MDP (Eqs. 11–16):**
  - State: $s_t = [t/T, \phi(y_t), \text{mem}/\text{mem}_{\max}, P_{\text{current}}/P_{\text{budget}}, \bar{U}_{\text{epi}}, \bar{U}_{\text{struct}}, \bar{U}_{\text{bnd}}]$
  - Actions: $\Delta t \in [1, 5]$, resolution $\in \{64^3, 128^3, 256^3\}$, sampler $\in \{\text{DDPM}, \text{DDIM}\}$, ROI weights $w \in [0.1, 2.0]$.
  - Reward: $r_t = \alpha \Delta\text{DSC}_t - \beta \frac{\text{FLOPs}_t}{\text{FLOPs}_{\text{budget}}} - \gamma \text{HD95}_t - \eta \bar{U}_{\text{bnd},t} - \kappa P_{\text{penalty}}$.
  - Standard SAC objectives $J_Q, J_\pi, J_\alpha$ with auto-tuned temperature $\alpha$.
- **Dynamic Resource Manager (Eqs. 17–19):**
  - Priority: $\pi_i = w_u \bar{U}_{\text{epi}}(R_i) + w_b \bar{U}_{\text{bnd}}(R_i) + w_s \bar{U}_{\text{struct}}(R_i) + w_d \text{DiagSig}(R_i)$
  - Capped-simplex allocation: $\tilde{r}_i = \text{clip}(\pi_i, r_{\min}, r_{\max}), \quad r_i = \frac{\tilde{r}_i}{\sum_j \tilde{r}_j} R_{\text{total}}$.

---

## 3. Reported Experimental Settings & Results (Tables VI–IX)

- **Training (Table VI, RTX 3090 24 GB):** PyTorch 2.1.0, CUDA 12.1, Ubuntu 22.04, `batch_size=2` (effective `8` via grad accum), `150` epochs, AdamW (`lr=1e-4`, `wd=1e-5`), cosine schedule with `5` warmup epochs, mixed `FP16/FP32`, N4 bias correction, `1 mm³` isotropic resampling, Z-score per volume, flips/rot `±15°`/elastic/gamma `0.9–1.1`.
- **Table VII (Tier 1 RTX 3090):** `UNet` (DSC 85.4%, HD95 6.54 mm, 3.2 GB), `TransUNet` (87.9%, 5.94 mm, 8.6 GB), `SwinUNet` (88.5%, 5.62 mm, 9.8 GB), `Diff-UNet` (89.3%, 5.31 mm, 12.4 GB), **`AGENT-DIFF-X Full` (92.1% DSC, 84.9% IoU, 4.42 mm HD95, 1.28 mm ASSD, 1.97 s, 4.2 GB, 210 W)**, **`AGENT-DIFF-X Lite` (87.9% DSC, 5.48 mm HD95, 1.45 s, 1.8 GB, 145 W)**.
- **Table VIII (Scaling):** Tier 2 (8 GB): only `UNet` (85.2%) & `AGENT-DIFF-X Lite` (87.9%, 1.8 GB) run; others OOM. Tier 3 (CPU/Mobile `<4 GB`): `UNet` (83.1%, 8.42 s Slow) & `AGENT-DIFF-X Minimal` (81.3%, 4.73 s, 0.8 GB, 9 W).
- **Table IX (Calibration):** `AGENT-DIFF-X`: `ECE=0.037, MCE=0.121, NLL=0.294` vs. `Bayesian SegNet` (`0.059 / 0.176 / 0.381`), `Ensemble UNet` (`0.063 / 0.184 / 0.392`), `MC Dropout` (`0.081 / 0.219 / 0.426`).

---

## 4. Documented Gaps, Ambiguities & Internal Defects (Critical Audit)

We **do not** invent missing details; all gaps below are explicitly recorded:

1. **Critical Data Availability Mismatch:** Page 8 cites `https://www.kaggle.com/datasets/uzairkhan45/breast-cancer-patients-mris`. Live verification confirms that dataset contains **~1,480 2D `.jpg`/`.png` classification slices (`Healthy`/`Sick`) with NO 3D NIfTI volumes and NO segmentation masks**. Therefore, exact 3D reproduction on that URL is impossible; we must use a genuine 3D breast DCE-MRI segmentation dataset (**MAMA-MIA** — already local with `1,504` valid 3D volumes + expert masks).
2. **Mathematical Ambiguity in Eq. (7):** Eq. (7) defines $U_{\text{epi}}(x) = \frac{1}{K}\sum_k p_k(1 - p_k)$, which is actually the **average per-pass Bernoulli variance** (expected aleatoric uncertainty), NOT true epistemic uncertainty ($\text{Var}_k(p_k)$ or BALD mutual information $H(\bar{p}) - \frac{1}{K}\sum_k H(p_k)$). Our implementation provides **both** (labeled separately).
3. **Eq. (6) vs. Eq. (4)–(5) Parameterization Conflict:** Eqs. (4)–(5) define noise prediction $\epsilon_\theta$, while Eq. (6) invokes velocity $\hat{v}(y_t, t, x)$ without defining conversion formulas.
4. **Unspecified Hyperparameters:** Exact input channel count `C`, W-MSA window size and encoder insertion depth, noise loss weighting $w_t$, SAC network widths/LR/$\gamma$/replay size/episode count $E$/$\mathcal{H}^*$, reward weights $(\alpha, \beta, \gamma, \eta, \kappa)$, ROI count $K$ & partitioning rule, `DiagSig(Ri)` formula, `r_min`/`r_max`/`R_total`, dropout probability $p_{\text{drop}}$, and train/val/test split.
5. **Internal Paper Errors / Typos:**
   - **Resolution mismatch:** Table V uses `128^3 / 64^3 / 32^3`; Sec. III-I & Alg. 1 state `64^3 / 128^3 / 256^3`.
   - **Figure 2 vs. Table VII:** Fig. 2 plots DSC on `82.0–86.0%`, conflicting with Table VII (`92.1%`).
   - **Cosine schedule:** $\bar{\alpha}_t = \cos^2(\frac{\pi}{2}\frac{t}{T})$ omits Nichol & Dhariwal's offset $s=0.008$.
   - **Algorithm typos:** Alg. 1 returns `y0 = 0`; Alg. 2 returns `πφ = 0`.
   - **Wrong references:** Ref `[16]` (*Okano & Watanabe, 2022*) is terahertz spectroscopy, not diffusion segmentation; Ref `[35]` (*Mahesh et al., 2025*) is EfficientNetB7 classification, not Diff-UNet; Ref `[10]` (DDPM) lists year `2024` instead of `2020`.
