from __future__ import annotations

import os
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
    """Split queue idle time from IPC/unpickle time for a timed ``queue.get``.

    ``timed_queue_get`` stamps ``get_start`` *before* a possibly blocking
    ``get()``. When the consumer is already blocked on an empty queue,
    ``get_start < enqueue``, and ``get_end - get_start`` includes producer
    idle time — that must not be reported as transfer.

    Returns:
        queue_wait_ms: how long the item sat in the queue after enqueue
            before the consumer's get attempt reached it
            (``max(0, get_start - enqueue)``).
        transfer_ms: time spent in ``get`` *after the item existed*
            (``get_end - max(get_start, enqueue)``), i.e. IPC / unpickle.
    """
    if enqueue_ns is None or get_start_ns is None or get_end_ns is None:
        return 0.0, 0.0
    enqueue = float(enqueue_ns)
    get_start = float(get_start_ns)
    get_end = float(get_end_ns)
    queue_wait_ms = max(0.0, (get_start - enqueue) / 1_000_000)
    # Only count get() time after the item is available; exclude blocked
    # waiting for the producer when get() started on an empty queue.
    transfer_ms = max(0.0, (get_end - max(get_start, enqueue)) / 1_000_000)
    return queue_wait_ms, transfer_ms


def va_split_cuda_sync_enabled() -> bool:
    """Whether VA-split should ``cuda.synchronize`` around timed GPU sections.

    Default on: needed so ``vlm_prefix_forward_ms`` / ``ae_step_ms`` measure GPU
    wall time rather than CPU launch time. Not required for CB numerical
    correctness on a single CUDA stream (ops already order themselves; result
    ``.cpu()`` / IPC still sync when data leaves the device).

    Disable for ablation: ``GR00T_VA_SPLIT_CUDA_SYNC=0`` (also accepts
    ``false`` / ``off`` / ``no``).
    """
    raw = os.environ.get("GR00T_VA_SPLIT_CUDA_SYNC", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


def synchronize_cuda_if_needed(device: str | torch.device) -> None:
    if not va_split_cuda_sync_enabled():
        return
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)
