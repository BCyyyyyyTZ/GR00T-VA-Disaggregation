from __future__ import annotations

import time
from typing import Any

import torch


def timed_queue_get(q, *args, **kwargs) -> tuple[Any, int, int]:
    start_ns = time.monotonic_ns()
    item = q.get(*args, **kwargs)
    end_ns = time.monotonic_ns()
    return item, start_ns, end_ns


def queue_wait_and_transfer_ms(
    enqueue_ns: float | int | None,
    get_start_ns: float | int | None,
    get_end_ns: float | int | None,
) -> tuple[float, float]:
    if enqueue_ns is None or get_start_ns is None or get_end_ns is None:
        return 0.0, 0.0
    return (
        max(0.0, (float(get_start_ns) - float(enqueue_ns)) / 1_000_000),
        max(0.0, (float(get_end_ns) - float(get_start_ns)) / 1_000_000),
    )


def synchronize_cuda_if_needed(device: str | torch.device) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)
