"""Check that PyTorch sees the GPU and can run a CUDA kernel on it.

    uv sync --extra cv
    uv run python scripts/check_gpu.py

Exits non-zero if CUDA is unavailable or the card's architecture isn't in the torch build
(e.g. a Blackwell RTX 50xx needs a cu128+ build; older wheels fail with "no kernel image").
"""

from __future__ import annotations

import sys
import time


def main() -> int:
    try:
        import torch
    except ImportError:
        print("torch not installed: run `uv sync --extra cv`")
        return 1

    print(f"torch {torch.__version__}  (built for CUDA {torch.version.cuda})")
    if not torch.cuda.is_available():
        print("CUDA not available: CPU-only build, or no driver / GPU.")
        return 1

    idx = torch.cuda.current_device()
    name = torch.cuda.get_device_name(idx)
    major, minor = torch.cuda.get_device_capability(idx)
    mem_gb = torch.cuda.get_device_properties(idx).total_memory / 1024**3
    arch = f"sm_{major}{minor}"
    archs = torch.cuda.get_arch_list()
    print(f"GPU {idx}: {name}  {arch}  {mem_gb:.1f} GB")
    print(f"torch build archs: {' '.join(archs)}")
    if arch not in archs and f"compute_{major}{minor}" not in archs:
        print(f"FAIL: this torch build has no kernels for {arch}; install a newer CUDA build.")
        return 1

    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    b = a @ a  # warm-up (cuBLAS init)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        b = a @ a
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    tflops = 20 * 2 * 4096**3 / dt / 1e12
    assert torch.isfinite(b).all().item()
    print(f"OK: fp16 matmul {tflops:.1f} TFLOPS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
