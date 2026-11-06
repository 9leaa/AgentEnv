#!/usr/bin/env python3
"""Run inside the cloud verl environment after dependency installation."""
import importlib.metadata
import json
import platform


def main():
    if platform.system() != "Linux":
        raise SystemExit("Run GPU acceptance on the Linux cloud host")
    import torch
    import vllm
    import flash_attn

    if not torch.cuda.is_available():
        raise SystemExit("torch.cuda.is_available() is false")
    a = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
    result = a @ a
    torch.cuda.synchronize()
    if not torch.all(result == 32).item():
        raise SystemExit("CUDA matrix multiplication produced an incorrect result")
    print(json.dumps({
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "torch_cuda": torch.version.cuda,
        "versions": {name: importlib.metadata.version(name)
                     for name in ["torch", "vllm", "flash-attn", "ray", "transformers"]},
        "cuda_matmul": "passed",
        "training": "not_yet_tested",
    }, indent=2))


if __name__ == "__main__":
    main()
