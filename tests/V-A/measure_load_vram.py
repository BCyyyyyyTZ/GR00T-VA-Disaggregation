#!/usr/bin/env python3
"""Load GR00T-N1.5 onto GPU (no inference) and report peak VRAM."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch


def bytes_to_gb(n: int) -> float:
    return n / (1024**3)


def gpu_mem_snapshot(device: torch.device) -> dict:
    free_b, total_b = torch.cuda.mem_get_info(device)
    return {
        "allocated_gb": round(bytes_to_gb(torch.cuda.memory_allocated(device)), 4),
        "reserved_gb": round(bytes_to_gb(torch.cuda.memory_reserved(device)), 4),
        "free_gb": round(bytes_to_gb(free_b), 4),
        "total_gb": round(bytes_to_gb(total_b), 4),
        "used_total_gb": round(bytes_to_gb(total_b - free_b), 4),
    }


def pick_emptiest_gpu() -> int:
    best_idx, best_free = 0, -1
    for i in range(torch.cuda.device_count()):
        free_b, _ = torch.cuda.mem_get_info(i)
        if free_b > best_free:
            best_free = free_b
            best_idx = i
    return best_idx


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default="/data1/miliang/models/GR00T-N1.5-3B",
        help="Local GR00T-N1.5 checkpoint path",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="Physical GPU index. Default: auto-pick emptiest visible GPU.",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Model load dtype",
    )
    parser.add_argument(
        "--log-dir",
        default="/data1/miliang/Isaac-GR00T-N1.5/logs/tests",
        help="Directory for JSON/text logs",
    )
    parser.add_argument(
        "--keep-alive-sec",
        type=float,
        default=0.0,
        help="Keep model on GPU for N seconds before exit (optional)",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available", file=sys.stderr)
        return 1

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map[args.dtype]

    # If CUDA_VISIBLE_DEVICES already set, count refers to remapped devices.
    if args.gpu is None:
        gpu_idx = pick_emptiest_gpu()
    else:
        # When CUDA_VISIBLE_DEVICES is unset, use absolute index via env remap.
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
            # Re-init is not possible after cuda init; set before any cuda call.
            # We already may have called device_count above only if gpu is None.
            # So for --gpu path without env, set env then import is already done:
            # torch.cuda will still see all GPUs unless we set env first.
            pass
        gpu_idx = 0 if "CUDA_VISIBLE_DEVICES" in os.environ else args.gpu

    device = torch.device(f"cuda:{gpu_idx}")
    torch.cuda.set_device(device)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_txt = log_dir / f"gr00t_n15_load_vram_{stamp}.log"
    log_json = log_dir / f"gr00t_n15_load_vram_{stamp}.json"

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        with open(log_txt, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    phys = os.environ.get("CUDA_VISIBLE_DEVICES", str(gpu_idx))
    log(f"=== GR00T-N1.5 load-only VRAM probe ===")
    log(f"time: {datetime.now().isoformat()}")
    log(f"model_path: {args.model_path}")
    log(f"dtype: {args.dtype}")
    log(f"CUDA_VISIBLE_DEVICES: {phys}")
    log(f"torch_device: {device}")
    log(f"gpu_name: {torch.cuda.get_device_name(device)}")
    log(f"before_load: {gpu_mem_snapshot(device)}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    # Import after device selection so CUDA_VISIBLE_DEVICES can take effect when
    # this script is launched with env already set.
    from gr00t.model.gr00t_n1 import GR00T_N1_5

    t0 = time.perf_counter()
    log("loading model to CPU/HF first (from_pretrained)...")
    model = GR00T_N1_5.from_pretrained(args.model_path, torch_dtype=dtype)
    model.eval()
    log(f"after_from_pretrained (still mostly CPU): {gpu_mem_snapshot(device)}")

    log(f"moving model to {device}...")
    model = model.to(device)
    torch.cuda.synchronize(device)
    load_sec = time.perf_counter() - t0

    peak_alloc = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    after = gpu_mem_snapshot(device)
    n_params = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())

    result = {
        "model_path": args.model_path,
        "dtype": args.dtype,
        "cuda_visible_devices": phys,
        "torch_device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "load_seconds": round(load_sec, 3),
        "num_params": n_params,
        "num_params_b": round(n_params / 1e9, 4),
        "param_bytes_gb": round(bytes_to_gb(param_bytes), 4),
        "buffer_bytes_gb": round(bytes_to_gb(buffer_bytes), 4),
        "after_load": after,
        "peak_allocated_gb": round(bytes_to_gb(peak_alloc), 4),
        "peak_reserved_gb": round(bytes_to_gb(peak_reserved), 4),
        "note": "Load-only; no forward/inference. Peak is torch CUDA allocator peak on this device.",
    }

    log("")
    log("=== RESULT ===")
    log(f"params: {result['num_params_b']}B")
    log(f"param+buffer size: {result['param_bytes_gb'] + result['buffer_bytes_gb']:.4f} GB")
    log(f"after_load allocated/reserved: {after['allocated_gb']} / {after['reserved_gb']} GB")
    log(f"PEAK allocated: {result['peak_allocated_gb']} GB")
    log(f"PEAK reserved:  {result['peak_reserved_gb']} GB")
    log(f"load_seconds: {result['load_seconds']}")
    log(f"log_txt: {log_txt}")
    log(f"log_json: {log_json}")

    with open(log_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    if args.keep_alive_sec > 0:
        log(f"keeping model on GPU for {args.keep_alive_sec}s...")
        time.sleep(args.keep_alive_sec)

    # Explicit cleanup
    del model
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    # Prefer setting CUDA_VISIBLE_DEVICES before torch CUDA init when --gpu given.
    # Parse only --gpu early if present.
    if "--gpu" in sys.argv and "CUDA_VISIBLE_DEVICES" not in os.environ:
        try:
            i = sys.argv.index("--gpu")
            os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[i + 1]
        except (ValueError, IndexError):
            pass
    raise SystemExit(main())
