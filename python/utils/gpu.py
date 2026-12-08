"""GPU memory management helpers tuned for 6GB VRAM GPUs (e.g., RTX 3050)."""

import gc
import torch


def get_device_info() -> dict:
    """Return basic CPU/CUDA device metadata."""
    cuda_available = torch.cuda.is_available()
    info = {
        "cuda_available": cuda_available,
        "device": "cuda" if cuda_available else "cpu",
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU",
    }
    if cuda_available:
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        info["vram_free_mb"] = round(free_bytes / (1024 * 1024), 1)
        info["vram_total_mb"] = round(total_bytes / (1024 * 1024), 1)
    return info


def release_gpu_memory() -> None:
    """Collect Python garbage and empty PyTorch CUDA cache to avoid VRAM OOM across stages."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
