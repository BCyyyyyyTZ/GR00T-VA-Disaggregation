from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gr00t.model.va_split_types import Gr00tPrefixFeature


@dataclass(frozen=True, slots=True)
class RequestEnvelope:
    request_id: str
    observation: dict[str, Any]
    sample_kwargs: dict[str, Any]
    enqueue_ns: int
    dequeue_start_ns: int | None = None
    dequeue_ns: int | None = None


@dataclass(frozen=True, slots=True)
class BatchRequestEnvelope:
    batch_id: str
    request_ids: tuple[str, ...]
    observation: dict[str, Any]
    sample_kwargs: dict[str, Any]
    enqueue_ns: int
    dequeue_start_ns: int | None = None
    dequeue_ns: int | None = None


@dataclass(frozen=True, slots=True)
class VLMWarmupRequest:
    request_id: str
    observation: dict[str, Any]
    batch_plan: tuple[tuple[int, int], ...]
    sample_kwargs: dict[str, Any]
    enqueue_ns: int


@dataclass(frozen=True, slots=True)
class VLMInitPrefixSlabRequest:
    request_id: str
    observation: dict[str, Any]
    sample_kwargs: dict[str, Any]
    enqueue_ns: int


@dataclass(frozen=True, slots=True)
class PrefixReady:
    request_id: str
    feature: Gr00tPrefixFeature
    num_steps: int
    sample_kwargs: dict[str, Any]
    timing: dict[str, float] | None = None
    slot_id: int = -1


@dataclass(frozen=True, slots=True)
class PrefixSlabReady:
    """One-time shared prefix slab transfer.

    The CUDA tensors in ``feature`` are sent through torch.multiprocessing once.
    On CUDA this uses PyTorch's CUDA IPC tensor transport; online messages only
    carry stable slot ids.
    """

    feature: Gr00tPrefixFeature
    capacity: int
    request_id: str | None = None
    timing: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class PrefixSlotReady:
    """Lightweight online prefix notification for a shared slab slot."""

    request_id: str
    slot_id: int
    num_steps: int
    sample_kwargs: dict[str, Any]
    timing: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class ActionResult:
    request_id: str
    actions: Any
    timing: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class WarmupComplete:
    request_id: str
    timing: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class PrefixSlabInitComplete:
    request_id: str
    timing: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class AEWarmup:
    request_id: str
    feature: Gr00tPrefixFeature
    batch_plan: tuple[tuple[int, int], ...]
    num_steps: int
    sample_kwargs: dict[str, Any]
    enqueue_ns: int


@dataclass(frozen=True, slots=True)
class ReleaseFeature:
    request_id: str
    slot_id: int


@dataclass(frozen=True, slots=True)
class PrefixSlotMove:
    request_id: str
    src_slot_id: int
    dst_slot_id: int


@dataclass(frozen=True, slots=True)
class ReleaseFeatures:
    released: tuple[ReleaseFeature, ...]
    moves: tuple[PrefixSlotMove, ...] = ()
    active_count: int | None = None


@dataclass(frozen=True, slots=True)
class WorkerError:
    request_id: str | None
    error: str
    traceback: str | None = None


@dataclass(frozen=True, slots=True)
class Shutdown:
    pass
