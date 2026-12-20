"""
Measured RTX 3050 6 GB Memory & Latency Profiler for AGENT-DIFF-X Tiers 3, 2, and 1.
Safely catches CUDA OOM on oversized configs and saves JSON report to outputs/phase2_profile/.
"""

import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phase2.models.agent_diff_x_backbone import AgentDiffXBackbone
from src.phase2.diffusion.diffusion_process import ConditionalDiffusionProcess
from src.phase2.resource_manager.resource_manager import detect_hardware_profile


def profile_config(name: str, cfg_kwargs: dict, spatial: tuple[int, int, int], device: str, precision: str, train_step: bool = True):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    result = {
        "name": name,
        "spatial": list(spatial),
        "device": device,
        "precision": precision,
        "train_step": train_step,
        "status": "UNKNOWN",
        "params_M": None,
        "latency_ms": None,
        "peak_alloc_mb": None,
        "peak_reserved_mb": None,
        "error": None,
    }
    try:
        model = AgentDiffXBackbone(**cfg_kwargs).to(device)
        diff = ConditionalDiffusionProcess(num_timesteps=200, schedule="cosine_offset").to(device)
        result["params_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)

        y0 = torch.randint(0, 2, (1, 1, *spatial), device=device).float()
        x_mri = torch.randn(1, 1, *spatial, device=device)
        t = torch.tensor([50], dtype=torch.long, device=device)
        yt, noise = diff.q_sample(y0 * 2.0 - 1.0, t)

        amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16 if precision == "fp16" else None
        use_amp = device == "cuda" and amp_dtype is not None

        if train_step:
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                out = model(yt, t, x_mri)
                loss = diff.compute_loss(out, noise, y0)["total"]
            loss.backward()
            opt.step()
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        else:
            model.eval()
            with torch.no_grad():
                t0 = time.perf_counter()
                with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                    _ = model(yt, t, x_mri)
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

        result["status"] = "OK"
        result["latency_ms"] = round(elapsed_ms, 2)
        if device == "cuda":
            result["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
            result["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2)
        del model, diff, y0, x_mri, yt, noise
    except Exception as exc:
        result["status"] = "OOM_OR_ERROR"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return result


def main():
    hw = detect_hardware_profile()
    device = "cuda" if hw["cuda_available"] else "cpu"
    print("Hardware:", json.dumps(hw, indent=2))

    profiles = [
        profile_config(
            "Tier3_32_fp32_train",
            dict(channels=(16, 32, 64, 128), mhsa_heads=2, film_hidden_dim=64, film_out_dim=128, wmsa_window_size=2, use_gradient_checkpointing=True),
            (32, 32, 32), device, "fp32", train_step=True,
        ),
        profile_config(
            "Tier2_64_bf16_ckpt_train",
            dict(channels=(32, 64, 128, 256), mhsa_heads=4, film_hidden_dim=128, film_out_dim=256, wmsa_window_size=4, use_gradient_checkpointing=True),
            (64, 64, 64), device, "bf16" if hw["bf16_supported"] else "fp16", train_step=True,
        ),
        profile_config(
            "Tier2_64_fp16_eval",
            dict(channels=(32, 64, 128, 256), mhsa_heads=4, film_hidden_dim=128, film_out_dim=256, wmsa_window_size=4, use_gradient_checkpointing=False),
            (64, 64, 64), device, "fp16", train_step=False,
        ),
        profile_config(
            "Tier1_128_bf16_ckpt_eval",
            dict(channels=(64, 128, 256, 512), mhsa_heads=8, film_hidden_dim=256, film_out_dim=512, wmsa_window_size=4, use_gradient_checkpointing=True),
            (128, 128, 128), device, "bf16" if hw["bf16_supported"] else "fp16", train_step=False,
        ),
    ]

    for r in profiles:
        print(json.dumps(r))

    out_dir = ROOT / "outputs" / "phase2_profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rtx3050_profile.json"
    out_path.write_text(json.dumps({"hardware": hw, "profiles": profiles}, indent=2), encoding="utf-8")
    print(f"Saved profile report to {out_path}")


if __name__ == "__main__":
    main()
