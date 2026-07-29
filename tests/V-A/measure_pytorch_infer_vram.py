#!/usr/bin/env python3
"""Run official-style PyTorch GR00T inference and report peak VRAM.

Mirrors deployment_scripts/gr00t_inference.py --inference-mode=pytorch,
with CUDA peak-memory accounting around load + get_action.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Ensure repo root is importable when launched from anywhere.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# deployment_scripts imports local modules without package prefix
sys.path.insert(0, str(REPO_ROOT / "deployment_scripts"))


def bytes_to_gb(n: int) -> float:
    return n / (1024**3)


def snapshot(device: torch.device) -> dict:
    free_b, total_b = torch.cuda.mem_get_info(device)
    return {
        "allocated_gb": round(bytes_to_gb(torch.cuda.memory_allocated(device)), 4),
        "reserved_gb": round(bytes_to_gb(torch.cuda.memory_reserved(device)), 4),
        "free_gb": round(bytes_to_gb(free_b), 4),
        "total_gb": round(bytes_to_gb(total_b), 4),
        "used_total_gb": round(bytes_to_gb(total_b - free_b), 4),
    }


# Early CUDA device pin (before importing heavy CUDA libs if possible).
if "--gpu" in sys.argv and "CUDA_VISIBLE_DEVICES" not in os.environ:
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[sys.argv.index("--gpu") + 1]
    except (ValueError, IndexError):
        pass

import torch  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default="/data1/miliang/models/GR00T-N1.5-3B",
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
        help="Default: demo_data/robot_sim.PickNPlace",
    )
    parser.add_argument("--data-config", default="fourier_gr1_arms_only")
    parser.add_argument("--embodiment-tag", default="gr1")
    parser.add_argument("--denoising-steps", type=int, default=4)
    parser.add_argument("--video-backend", default="decord", choices=["decord", "torchcodec"])
    parser.add_argument("--gpu", type=int, default=2, help="Physical GPU index (via CUDA_VISIBLE_DEVICES)")
    parser.add_argument(
        "--log-dir",
        default=str(REPO_ROOT / "logs" / "tests"),
    )
    parser.add_argument("--warmup", type=int, default=1, help="Warmup get_action calls before measuring peak")
    parser.add_argument("--iters", type=int, default=3, help="Timed get_action iterations after warmup")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA unavailable", file=sys.stderr)
        return 1

    # With CUDA_VISIBLE_DEVICES set, always use cuda:0
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_txt = log_dir / f"gr00t_n15_pytorch_infer_vram_{stamp}.log"
    log_json = log_dir / f"gr00t_n15_pytorch_infer_vram_{stamp}.json"

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        with open(log_txt, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    import gr00t
    from gr00t.data.dataset import LeRobotSingleDataset
    from gr00t.experiment.data_config import load_data_config
    from gr00t.model.policy import Gr00tPolicy

    repo_path = Path(gr00t.__file__).resolve().parents[1]
    dataset_path = args.dataset_path or str(repo_path / "demo_data" / "robot_sim.PickNPlace")

    log("=== GR00T-N1.5 PyTorch inference VRAM probe ===")
    log(f"time: {datetime.now().isoformat()}")
    log(f"model_path: {args.model_path}")
    log(f"dataset_path: {dataset_path}")
    log(f"data_config: {args.data_config}")
    log(f"embodiment_tag: {args.embodiment_tag}")
    log(f"denoising_steps: {args.denoising_steps}")
    log(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    log(f"torch_device: {device}")
    log(f"gpu_name: {torch.cuda.get_device_name(device)}")
    log(f"before: {snapshot(device)}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    data_config = load_data_config(args.data_config)
    modality_config = data_config.modality_config()
    modality_transform = data_config.transform()

    log("loading Gr00tPolicy (pytorch path)...")
    policy = Gr00tPolicy(
        model_path=args.model_path,
        embodiment_tag=args.embodiment_tag,
        modality_config=modality_config,
        modality_transform=modality_transform,
        denoising_steps=args.denoising_steps,
        device=str(device),
    )
    torch.cuda.synchronize(device)
    after_load = snapshot(device)
    peak_after_load_alloc = torch.cuda.max_memory_allocated(device)
    peak_after_load_reserved = torch.cuda.max_memory_reserved(device)
    load_sec = time.perf_counter() - t0
    log(f"after_load: {after_load}")
    log(
        f"peak_after_load allocated/reserved: "
        f"{bytes_to_gb(peak_after_load_alloc):.4f} / {bytes_to_gb(peak_after_load_reserved):.4f} GB"
    )

    dataset = LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=policy.modality_config,
        video_backend=args.video_backend,
        video_backend_kwargs=None,
        transforms=None,
        embodiment_tag=args.embodiment_tag,
    )
    step_data = dataset[0]
    log(f"dataset sample keys: {list(step_data.keys())}")

    # Warmup (also establishes allocator peaks for real inference)
    for i in range(args.warmup):
        _ = policy.get_action(step_data)
        torch.cuda.synchronize(device)
        log(f"warmup[{i}] mem: {snapshot(device)}")

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    infer_times = []
    last_action = None
    for i in range(args.iters):
        t1 = time.perf_counter()
        last_action = policy.get_action(step_data)
        torch.cuda.synchronize(device)
        infer_times.append(time.perf_counter() - t1)
        log(f"iter[{i}] {infer_times[-1]*1000:.1f} ms  mem={snapshot(device)}")

    peak_infer_alloc = torch.cuda.max_memory_allocated(device)
    peak_infer_reserved = torch.cuda.max_memory_reserved(device)
    # Overall peak across whole process: re-read current max is only since last reset.
    # Also report steady-state after_load + infer delta.
    after_infer = snapshot(device)

    log("\n=== PyTorch Inference Results ===")
    assert last_action is not None
    for key, value in last_action.items():
        shape = getattr(value, "shape", None)
        log(f"{key} {shape}")

    result = {
        "mode": "pytorch",
        "model_path": args.model_path,
        "dataset_path": dataset_path,
        "data_config": args.data_config,
        "embodiment_tag": args.embodiment_tag,
        "denoising_steps": args.denoising_steps,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(device),
        "load_seconds": round(load_sec, 3),
        "after_load": after_load,
        "peak_after_load_allocated_gb": round(bytes_to_gb(peak_after_load_alloc), 4),
        "peak_after_load_reserved_gb": round(bytes_to_gb(peak_after_load_reserved), 4),
        "after_infer": after_infer,
        "peak_infer_allocated_gb": round(bytes_to_gb(peak_infer_alloc), 4),
        "peak_infer_reserved_gb": round(bytes_to_gb(peak_infer_reserved), 4),
        # Practical total peak ≈ max(load peak, infer peak measured after reset).
        # Infer reset loses load peak; report both and an estimated total.
        "estimated_total_peak_allocated_gb": round(
            max(bytes_to_gb(peak_after_load_alloc), bytes_to_gb(peak_infer_alloc)), 4
        ),
        "estimated_total_peak_reserved_gb": round(
            max(bytes_to_gb(peak_after_load_reserved), bytes_to_gb(peak_infer_reserved)), 4
        ),
        "infer_latency_ms": [round(t * 1000, 2) for t in infer_times],
        "infer_latency_mean_ms": round(sum(infer_times) / len(infer_times) * 1000, 2),
        "action_shapes": {k: list(getattr(v, "shape", [])) for k, v in last_action.items()},
    }

    log("\n=== RESULT ===")
    log(f"after_load allocated/reserved: {after_load['allocated_gb']} / {after_load['reserved_gb']} GB")
    log(
        f"peak_infer allocated/reserved: "
        f"{result['peak_infer_allocated_gb']} / {result['peak_infer_reserved_gb']} GB"
    )
    log(
        f"estimated_total_peak allocated/reserved: "
        f"{result['estimated_total_peak_allocated_gb']} / {result['estimated_total_peak_reserved_gb']} GB"
    )
    log(f"infer_latency_mean_ms: {result['infer_latency_mean_ms']}")
    log(f"log_txt: {log_txt}")
    log(f"log_json: {log_json}")

    with open(log_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
