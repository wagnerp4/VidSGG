"""Device resolution helpers (replaces hardcoded .cuda(0) calls from v1)."""

from __future__ import annotations

import warnings
import torch


def _cuda_arch_supported() -> bool:
    """Return True if CUDA device 0 compute capability is compiled into this PyTorch build."""
    if not torch.cuda.is_available():
        return False
    try:
        major, minor = torch.cuda.get_device_capability(0)
        cap = f"sm_{major}{minor}"
        arch_list = torch.cuda.get_arch_list()
        if arch_list and cap not in arch_list:
            # Check if any compiled sm_XY has major <= device major and same/lower compat?
            # Actually PTX/cubin mismatch (e.g. sm_61 on cu128 builds with min sm_70) fails at runtime.
            min_sm = min(
                int(a.split("_")[1].rstrip("a"))
                for a in arch_list
                if a.startswith("sm_") and a.split("_")[1].rstrip("a").isdigit()
            )
            if major * 10 + minor < min_sm:
                warnings.warn(
                    f"CUDA device capability {cap} is older than PyTorch min arch sm_{min_sm}; falling back to CPU.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return False
        return True
    except Exception:
        return True


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve a torch.device cleanly across CUDA, MPS, and CPU."""
    if requested == "auto":
        if _cuda_arch_supported():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not _cuda_arch_supported():
        return torch.device("cpu")
    return device
