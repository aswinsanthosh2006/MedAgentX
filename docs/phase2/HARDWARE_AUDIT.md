# Verified Hardware & Software Audit

> **Audit Date:** 20 December 2026 | **Mode:** Read-only inspection  
> **Host Workspace:** `F:\Medagentx`

---

## 1. GPU (Verified via `nvidia-smi` & `torch.cuda`)

| Property | Measured Value |
| :--- | :--- |
| Model | **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (Ampere, `sm_86`) |
| Dedicated VRAM | `6,144 MiB` (`6,143.5 MiB` reported by PyTorch) |
| Idle Free VRAM | `5,161.0 MiB` (`~1,077 MiB` occupied by Windows WDDM display) |
| Compute Capability | `8.6` (`20` SMs / multiprocessors) |
| Driver / CUDA Runtime | Driver `595.79` | CUDA `13.2` | cuDNN `92000` |
| FP16 / BF16 Support | FP16: **Yes** | BF16: **Yes** (`torch.cuda.is_bf16_supported() == True`) |
| TF32 Default (`matmul`) | `False` (hardware-supported on CC `8.6` when opted in) |
| Idle Temp / Power | `42°C` | `7 W / 75 W` TDP |

## 2. CPU, RAM & Storage

| Resource | Measured Value |
| :--- | :--- |
| CPU | **AMD Ryzen 5 7640HS w/ Radeon 760M Graphics** (`6` cores / `12` logical threads, `4.30 GHz` max) |
| RAM | **`15.19 GB`** total (`2 × 8 GB Hynix DDR5-5600`) — **`2.47 GB` free** at snapshot *(note: close heavy background apps before large training/caching)* |
| Disk `C:\` | `243.81 GB` total / **`23.06 GB` free** |
| Disk `D:\` | `230.90 GB` total / **`28.34 GB` free** |
| Disk `F:\` | `931.51 GB` total / **`781.82 GB` free** *(store all caches, checkpoints, preprocessed data, and outputs on `F:\`)* |

## 3. Software Environment (`.venv`)

- **OS:** Microsoft Windows 11 Home Single Language (`10.0.26300`, 64-bit)
- **Python:** `3.11.9` (`D:\NIt\python.exe` backing `F:\Medagentx\.venv`)
- **PyTorch:** `2.12.1+cu132` (`CUDA Available: True`)
- **Installed ML Packages Verified:** `numpy 2.4.6`, `scipy 1.17.1`, `nibabel 5.4.2`, `nnunetv2 2.8.1`, `matplotlib 3.11.2`, `pandas 3.0.6`, `psutil 7.2.2`, `scikit-learn 1.9.1`, `scikit-image 0.26.0`, `einops 0.8.2`, `timm 1.0.22`, `tqdm 4.70.1`.
- **Not Installed in `.venv`:** `monai`, `captum`, `torchio`, `gymnasium`, `tensorboard` *(none required for our core PyTorch replication & extension)*.

## 4. Feasibility Implications for Phase A (RTX 3050 6 GB) vs. Phase B (RTX 3090 24 GB)

- **Feasible on RTX 3050 6 GB (Phase A):** Complete modular code implementation, unit tests, forward/backward + gradient verification, Tier 3 (`32^3`) & Tier 2 (`64^3`, `bs=1`, AMP FP16/BF16, grad accum) training sanity checks, full diffusion + MC-dropout uncertainty + SAC MDP simulation/integration, dynamic resource manager, novel reliability supervisor, and memory/latency profiling.
- **Deferred to Higher-VRAM GPU (Phase B — RTX 3090 24 GB / College Quadro GV100 32 GB):** Full 150-epoch Tier 1 (`128^3`, `batch_size=2`, grad accum `4`) training, 5-fold baseline comparisons (`UNet`, `TransUNet`, `SwinUNet`, `Diff-UNet`, `nnU-Net`), and full 306-case MAMA-MIA `test_split` evaluation.
- **Important RAM Caution:** Because only `2.47 GB` host RAM was free during inspection, Phase A scripts must avoid loading full 3D datasets into RAM (`nibabel` lazy loading, `batch_size=1`, `num_workers=0` on Windows unless needed).
