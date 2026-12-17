"""
Hardware Monitor for edge device resource telemetry.
"""

import time
import psutil

try:
    import torch as _torch
    _TORCH_AVAILABLE = True
except ImportError:
    _torch = None
    _TORCH_AVAILABLE = False


class HardwareMonitor:
    """Monitors and reports CPU, RAM, and GPU VRAM usage during a process."""

    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.start_vram = 0
        self.peak_vram = 0

    def start(self):
        """Start tracking time and reset peak memory."""
        self.start_time = time.time()
        psutil.cpu_percent(interval=None)  # Prime non-blocking CPU % measurement
        if _TORCH_AVAILABLE and _torch.cuda.is_available():
            _torch.cuda.reset_peak_memory_stats()
            self.start_vram = _torch.cuda.memory_allocated()

    def stop(self) -> dict:
        """Stop tracking and return the telemetry report."""
        self.end_time = time.time()
        duration = self.end_time - self.start_time if self.start_time else 0.0
        
        cpu_percent = psutil.cpu_percent(interval=None)
        ram_percent = psutil.virtual_memory().percent
        
        peak_vram_mb = "N/A"
        if _TORCH_AVAILABLE and _torch.cuda.is_available():
            peak_vram_bytes = _torch.cuda.max_memory_allocated()
            peak_vram_mb = peak_vram_bytes / (1024 * 1024)
            self.peak_vram = peak_vram_mb
            
        return {
            "duration_seconds": round(duration, 2),
            "cpu_percent": cpu_percent,
            "ram_percent": ram_percent,
            "peak_vram_mb": round(peak_vram_mb, 2) if isinstance(peak_vram_mb, float) else peak_vram_mb
        }
