#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import statistics
import threading
import time
from typing import Any

import numpy as np
import torch

from gr00t.serving.va_split.timing import va_split_cuda_sync_enabled

DEFAULT_MODEL_PATH = "/data1/miliang/models/GR00T-N1.7-3B"
DEFAULT_EMBODIMENT_TAG = "real_g1_relative_eef_relative_joints"
COMPILE_WARMUP_MAX_BATCH_SIZE = 24
# Static-shape AE compile (dynamic=False): warm every batch size once via the
# online lane-pool / step_once path (see AEWorker.warmup_denoise_batch).
# N=24 matches default max_prefix_slots (= max_vlm_batch * 3).
COMPILE_WARMUP_BATCH_PLAN: tuple[tuple[int, int], ...] = tuple(
    (batch_size, 1) for batch_size in range(1, 25)
)
PYTORCH_COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile GR00T monolithic and VA-split inference modes.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dataset-path", default=None)
    parser.add_argument("--data-config", default="checkpoint_processor")
    parser.add_argument("--embodiment-tag", default=DEFAULT_EMBODIMENT_TAG)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt", default="move to the target")
    parser.add_argument(
        "--mode",
        choices=["monolithic", "monolithic-batch", "split-no-mps", "split-mps"],
        default="split-mps",
    )
    parser.add_argument("--num-requests", type=int, default=200)
    parser.add_argument("--request-rate-hz", type=float, default=8.0)
    parser.add_argument(
        "--arrival-seed",
        type=int,
        default=0,
        help="RNG seed for Poisson inter-arrival times (OpenPI-compatible)",
    )
    parser.add_argument("--max-inflight", type=int, default=999)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--denoising-steps", type=int, default=4)
    parser.add_argument("--warmup-requests", type=int, default=2)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--max-ae-batch-size", type=int, default=999)
    parser.add_argument("--max-vlm-batch-size", type=int, default=8)
    parser.add_argument("--max-vlm-wait-ms", type=float, default=1.0)
    parser.add_argument("--max-prefix-slots", type=int, default=None)
    parser.add_argument("--max-wait-ms", type=float, default=1.0)
    parser.add_argument("--ae-sm-percent", type=int, default=0)
    parser.add_argument("--vlm-sm-percent", type=int, default=0)
    parser.add_argument("--pytorch-compile-mode", choices=PYTORCH_COMPILE_MODES, default=None)
    parser.add_argument("--json-output", default="logs/V-A/profile.json")
    parser.add_argument("--require-mps-env", dest="require_mps_env", action="store_true", default=True)
    parser.add_argument("--no-require-mps-env", dest="require_mps_env", action="store_false")
    return parser.parse_args(argv)


def summarize_latencies(latency_ms: list[float]) -> dict[str, float]:
    if not latency_ms:
        return {
            "latency_mean_ms": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p90_ms": 0.0,
            "latency_p95_ms": 0.0,
            "latency_p99_ms": 0.0,
        }
    values = sorted(latency_ms)
    return {
        "latency_mean_ms": round(statistics.fmean(values), 3),
        "latency_p50_ms": round(_percentile(values, 50), 3),
        "latency_p90_ms": round(_percentile(values, 90), 3),
        "latency_p95_ms": round(_percentile(values, 95), 3),
        "latency_p99_ms": round(_percentile(values, 99), 3),
    }


def _percentile(values: list[float], percentile: float) -> float:
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * percentile / 100.0
    low = int(rank)
    high = min(low + 1, len(values) - 1)
    weight = rank - low
    return values[low] * (1.0 - weight) + values[high] * weight


def cuda_memory_summary() -> dict[str, float | str]:
    if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
        return {"cuda": "unavailable"}
    device = torch.device("cuda:0")
    try:
        allocated = torch.cuda.max_memory_allocated(device) / (1024**3)
        reserved = torch.cuda.max_memory_reserved(device) / (1024**3)
        gpu_name = torch.cuda.get_device_name(device)
    except RuntimeError:
        # Parent process in VA-split may not own a CUDA context.
        return {"cuda": "unavailable_in_process"}
    return {
        "cuda": "available",
        "peak_allocated_gb": round(allocated, 4),
        "peak_reserved_gb": round(reserved, 4),
        "gpu_name": gpu_name,
    }


def reset_cuda_peak_memory_stats() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() <= 0:
        return
    try:
        torch.cuda.reset_peak_memory_stats(torch.device("cuda:0"))
    except RuntimeError:
        # Split modes run model workers in child processes; the profiler parent
        # can see CUDA as available without a usable local device context.
        return


def build_policy(args: argparse.Namespace):
    if args.mode == "split-mps" and args.require_mps_env:
        if not os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
            raise RuntimeError("split-mps mode requires CUDA_MPS_PIPE_DIRECTORY; use scripts/run_va_split_mps.sh")

    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from gr00t.serving.batching import MonolithicBatchingPolicy

    use_split = args.mode in {"split-no-mps", "split-mps"}
    base_policy = Gr00tPolicy(
        embodiment_tag=args.embodiment_tag,
        model_path=args.model_path,
        device=args.device,
        denoising_steps=args.denoising_steps,
        use_va_split=use_split,
        va_split_max_ae_batch_size=args.max_ae_batch_size,
        va_split_max_vlm_batch_size=args.max_vlm_batch_size,
        va_split_max_vlm_wait_ms=args.max_vlm_wait_ms,
        va_split_max_prefix_slots=args.max_prefix_slots,
        va_split_result_timeout_s=args.timeout_s,
        ae_sm_percent=args.ae_sm_percent if args.mode == "split-mps" else 0,
        vlm_sm_percent=args.vlm_sm_percent if args.mode == "split-mps" else 0,
        pytorch_compile_mode=args.pytorch_compile_mode,
    )
    sample_obs = build_synthetic_observation(base_policy, args.prompt)
    policy = base_policy
    if args.mode == "monolithic-batch":
        policy = MonolithicBatchingPolicy(
            base_policy,
            max_batch_size=args.batch_size,
            max_wait_ms=args.max_wait_ms,
            result_timeout_s=args.timeout_s,
        )
    return policy, sample_obs, f"synthetic:{base_policy.embodiment_tag.value}"


def build_synthetic_observation(policy, prompt: str) -> dict[str, Any]:
    modality_configs = policy.get_modality_config()
    processor = policy.processor
    embodiment_value = policy.embodiment_tag.value
    image_h, image_w = _processor_image_size(processor)

    observation: dict[str, Any] = {"video": {}, "state": {}, "language": {}}
    video_horizon = len(modality_configs["video"].delta_indices)
    for key in modality_configs["video"].modality_keys:
        # Random pixels: all-zero images are fine for latency profiling, but
        # all-zero *state* breaks relative EEF rot6d decode (norm=0 -> NaN/SVD).
        observation["video"][key] = np.random.randint(
            0,
            256,
            size=(1, video_horizon, image_h, image_w, 3),
            dtype=np.uint8,
        )

    state_horizon = len(modality_configs["state"].delta_indices)
    for key in modality_configs["state"].modality_keys:
        observation["state"][key] = np.random.randn(
            1,
            state_horizon,
            _state_dim(processor, embodiment_value, key),
        ).astype(np.float32)

    language_key = modality_configs["language"].modality_keys[0]
    observation["language"][language_key] = [[prompt]]
    return observation


def _processor_image_size(processor) -> tuple[int, int]:
    image_target_size = getattr(processor, "image_target_size", None)
    if image_target_size and len(image_target_size) >= 2:
        return int(image_target_size[0]), int(image_target_size[1])
    edge = int(getattr(processor, "shortest_image_edge", 256) or 256)
    return edge, edge


def _state_dim(processor, embodiment_value: str, key: str) -> int:
    norm_params = getattr(
        getattr(processor, "state_action_processor", None),
        "norm_params",
        {},
    )
    try:
        dim = norm_params[embodiment_value]["state"][key]["dim"]
        return int(dim.item() if hasattr(dim, "item") else dim)
    except KeyError as exc:
        raise KeyError(
            f"Cannot infer state dimension for {embodiment_value}:{key} from checkpoint statistics"
        ) from exc


def pytorch_compile_warmup_batch_plan(max_batch_size: int) -> tuple[tuple[int, int], ...]:
    if max_batch_size <= 0:
        raise ValueError("max_batch_size must be positive")
    plan = []
    previous_size = None
    for batch_size, repeats in COMPILE_WARMUP_BATCH_PLAN:
        clamped_size = min(batch_size, max_batch_size)
        if clamped_size == previous_size:
            continue
        plan.append((clamped_size, repeats))
        previous_size = clamped_size
    return tuple(plan)


def profile_warmup_max_batch_size(args: argparse.Namespace) -> int:
    absolute_cap = COMPILE_WARMUP_MAX_BATCH_SIZE
    if args.mode in {"monolithic", "monolithic-batch"}:
        return min(absolute_cap, max(1, int(args.batch_size)))
    prefix_capacity = (
        int(args.max_prefix_slots)
        if args.max_prefix_slots is not None
        else int(args.max_vlm_batch_size) * 3
    )
    return min(
        absolute_cap,
        max(1, prefix_capacity),
        max(1, int(args.max_ae_batch_size)),
    )


def _make_fixed_size_batch_observation(sample_obs: dict[str, Any], batch_size: int) -> dict[str, Any]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if batch_size == 1:
        return copy.deepcopy(sample_obs)
    return _repeat_batch_observation(sample_obs, batch_size)


def _repeat_batch_observation(value: Any, batch_size: int) -> Any:
    if isinstance(value, dict):
        return {key: _repeat_batch_observation(item, batch_size) for key, item in value.items()}
    if torch.is_tensor(value):
        return torch.cat([value.clone() for _ in range(batch_size)], dim=0)
    if isinstance(value, np.ndarray):
        return np.concatenate([value.copy() for _ in range(batch_size)], axis=0)
    if isinstance(value, list):
        if len(value) == 1:
            return [copy.deepcopy(value[0]) for _ in range(batch_size)]
        return [copy.deepcopy(value) for _ in range(batch_size)]
    if isinstance(value, tuple):
        if len(value) == 1:
            return tuple(copy.deepcopy(value[0]) for _ in range(batch_size))
        return tuple(copy.deepcopy(value) for _ in range(batch_size))
    return copy.deepcopy(value)


def warmup_pytorch_compile_shapes(policy, sample_obs: dict[str, Any], args: argparse.Namespace) -> None:
    warmup_policy = getattr(policy, "_policy", policy) if args.mode == "monolithic-batch" else policy
    batch_plan = pytorch_compile_warmup_batch_plan(profile_warmup_max_batch_size(args))
    if hasattr(warmup_policy, "warmup_ae_compile_shapes"):
        warmup_policy.warmup_ae_compile_shapes(copy.deepcopy(sample_obs), batch_plan)
        return
    for batch_size, repeats in batch_plan:
        observation = _make_fixed_size_batch_observation(sample_obs, batch_size)
        for _ in range(repeats):
            warmup_policy.get_action(copy.deepcopy(observation))


def warmup_va_split_service(policy, sample_obs: dict[str, Any], args: argparse.Namespace) -> None:
    if args.mode not in {"split-no-mps", "split-mps"}:
        return
    if hasattr(policy, "warmup_va_split_prefix_slab"):
        policy.warmup_va_split_prefix_slab(copy.deepcopy(sample_obs))


def make_poisson_arrival_times(*, num_requests: int, request_rate_hz: float, seed: int) -> np.ndarray:
    """Return absolute offsets (seconds) for a Poisson arrival process.

    Inter-arrival times are i.i.d. Exp(request_rate_hz); offsets are the cumsum,
    matching VL-A-Disaggregation / OpenPI profile behavior.
    """
    if num_requests <= 0:
        raise ValueError("num_requests must be positive")
    if request_rate_hz <= 0:
        raise ValueError("request_rate_hz must be positive")
    rng = np.random.default_rng(seed)
    inter_arrivals = rng.exponential(scale=1.0 / request_rate_hz, size=num_requests)
    return np.cumsum(inter_arrivals, dtype=np.float64)


def run_workload(policy, sample_obs: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    warmup_va_split_service(policy, sample_obs, args)
    if args.pytorch_compile_mode is not None:
        warmup_pytorch_compile_shapes(policy, sample_obs, args)
    for _ in range(args.warmup_requests):
        policy.get_action(copy.deepcopy(sample_obs))

    latency_ms: list[float] = []
    timings: list[dict[str, float]] = []
    errors: list[str] = []
    semaphore = threading.Semaphore(args.max_inflight)
    start_s = time.perf_counter()
    if args.request_rate_hz > 0:
        arrival_offsets_s = make_poisson_arrival_times(
            num_requests=args.num_requests,
            request_rate_hz=args.request_rate_hz,
            seed=args.arrival_seed,
        )
        arrival_process = "poisson"
    else:
        arrival_offsets_s = np.zeros(args.num_requests, dtype=np.float64)
        arrival_process = "as_fast_as_possible"

    def one_request(index: int):
        del index
        with semaphore:
            t0 = time.perf_counter()
            action = policy.get_action(copy.deepcopy(sample_obs))
            elapsed = (time.perf_counter() - t0) * 1000
            timing = {}
            if hasattr(policy, "get_last_policy_timing"):
                timing = policy.get_last_policy_timing()
            return elapsed, timing, action

    futures = []
    with ThreadPoolExecutor(max_workers=max(1, args.max_inflight)) as executor:
        for index in range(args.num_requests):
            target_s = start_s + float(arrival_offsets_s[index])
            now = time.perf_counter()
            if now < target_s:
                time.sleep(target_s - now)
            futures.append(executor.submit(one_request, index))
        for future in as_completed(futures, timeout=args.timeout_s):
            try:
                elapsed, timing, _ = future.result(timeout=0)
                latency_ms.append(float(elapsed))
                if timing:
                    timings.append(timing)
            except Exception as exc:
                errors.append(str(exc))

    wall_s = time.perf_counter() - start_s
    return {
        "success_count": len(latency_ms),
        "error_count": len(errors),
        "errors": errors[:5],
        "throughput_req_s": round(len(latency_ms) / wall_s, 3) if wall_s > 0 else 0.0,
        "latency_ms": [round(value, 3) for value in latency_ms],
        "arrival_process": arrival_process,
        "arrival_seed": int(args.arrival_seed) if arrival_process == "poisson" else None,
        **summarize_latencies(latency_ms),
        "timing_means": _mean_timing_fields(timings),
    }


def _mean_timing_fields(timings: list[dict[str, float]]) -> dict[str, float]:
    if not timings:
        return {}
    keys = sorted({key for timing in timings for key in timing})
    means = {}
    for key in keys:
        values = [float(timing[key]) for timing in timings if key in timing]
        if values:
            means[key] = round(statistics.fmean(values), 3)
    return means


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.num_requests <= 0:
        raise ValueError("--num-requests must be positive")
    if args.max_inflight <= 0:
        raise ValueError("--max-inflight must be positive")

    policy, sample_obs, dataset_path = build_policy(args)
    try:
        reset_cuda_peak_memory_stats()
        workload = run_workload(policy, sample_obs, args)
        result = {
            "mode": args.mode,
            "model_path": args.model_path,
            "dataset_path": dataset_path,
            "data_config": args.data_config,
            "embodiment_tag": args.embodiment_tag,
            "denoising_steps": args.denoising_steps,
            "num_requests": args.num_requests,
            "request_rate_hz": args.request_rate_hz,
            "arrival_seed": args.arrival_seed,
            "max_inflight": args.max_inflight,
            "scheduler": {
                "batch_size": args.batch_size,
                "max_wait_ms": args.max_wait_ms,
                "max_ae_batch_size": args.max_ae_batch_size,
                "max_vlm_batch_size": args.max_vlm_batch_size,
                "max_vlm_wait_ms": args.max_vlm_wait_ms,
                "max_prefix_slots": args.max_prefix_slots,
                "ae_sm_percent": args.ae_sm_percent,
                "vlm_sm_percent": args.vlm_sm_percent,
                "pytorch_compile_mode": args.pytorch_compile_mode,
                "compile_warmup_max_batch_size": (
                    profile_warmup_max_batch_size(args)
                    if args.pytorch_compile_mode is not None
                    else None
                ),
                "va_split_cuda_sync": va_split_cuda_sync_enabled(),
            },
            "workload": workload,
            "cuda_memory": cuda_memory_summary(),
        }
        output = Path(args.json_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: result["workload"][k] for k in ("success_count", "error_count", "throughput_req_s", "latency_mean_ms", "latency_p95_ms")}, indent=2))
        print(f"json_output: {output}")
        return 0
    finally:
        if hasattr(policy, "shutdown"):
            policy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
