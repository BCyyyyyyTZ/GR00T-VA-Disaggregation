# GR00T N1.5 VLM-AE Disaggregation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement an `ours` VLM-AE disaggregated scheduler for GR00T N1.5, plus a fair monolithic FCFS batching baseline, profiling modes, and launch scripts.

**Architecture:** Keep GR00T's existing monolithic `Gr00tPolicy.get_action()` behavior unchanged by default. Add a split model API that separates reusable VLM/prefix work from AE denoise steps, then route split inference through two worker processes connected by queues. Add a separate monolithic FCFS batching wrapper because GR00T is batch-capable at model/policy level, but current ZMQ/HTTP serving handles one request synchronously at a time.

**Tech Stack:** Python 3.10, PyTorch, torch.multiprocessing, ZeroMQ/FastAPI serving entry points, pytest, NVIDIA MPS, shell scripts.

---

## Current GR00T Facts To Preserve

- `gr00t/model/policy.py` already accepts batched observations in `Gr00tPolicy.get_action()`: it only unsqueezes inputs when state tensors are not batched, then calls transforms, model inference, and unnormalization.
- `gr00t/model/gr00t_n1.py` has the natural split point:
  - `prepare_input(inputs)`
  - `backbone(backbone_inputs)`
  - `action_head.get_action(backbone_outputs, action_inputs)`
- `gr00t/model/action_head/flow_matching_action_head.py` runs VLM-conditioned action generation as:
  - `process_backbone_output(backbone_output)`
  - `state_encoder(action_input.state, embodiment_id)`
  - initialize `actions = torch.randn(B, action_horizon, action_dim)`
  - for each denoise step, build action embeddings, concatenate `state_features`, `future_tokens`, and `action_features`, run DiT, decode velocity, and Euler update.
- `gr00t/eval/service.py` and `gr00t/eval/robot.py` currently use a synchronous request/reply handler. That means baseline serving does not batch independent client requests even though the policy/model can run a batched tensor.
- Keep TensorRT support out of the first split implementation. The first target is PyTorch GR00T N1.5.

## Target Modes

The implementation should support four comparable profile modes:

- `monolithic`: existing single-request `Gr00tPolicy.get_action()` path.
- `monolithic-batch`: new baseline FCFS batching wrapper around `Gr00tPolicy.get_action()`; one model process, one full monolithic batch forward per group.
- `split-no-mps`: new VLM-AE split runtime without requiring MPS.
- `split-mps`: new VLM-AE split runtime launched under NVIDIA MPS, with optional VLM/AE SM percentage env overrides.

The workload generator must use the same observation source, request rate, max inflight, denoising steps, timeout, and warmup settings across all modes.

## File Structure

Create:

- `gr00t/model/va_split_types.py`
  - Dataclasses for `Gr00tPrefixFeature` and `Gr00tDenoiseState`.
- `gr00t/serving/va_split/__init__.py`
  - Export runtime and message types.
- `gr00t/serving/va_split/types.py`
  - Queue protocol dataclasses: request, batched request, prefix-ready, action result, release, worker error, shutdown.
- `gr00t/serving/va_split/timing.py`
  - Small timing helpers for queue wait, IPC transfer, and CUDA synchronization.
- `gr00t/serving/va_split/prefix_feature_pool.py`
  - AE-side dense lane pool for `Gr00tPrefixFeature` tensor slabs.
- `gr00t/serving/va_split/vlm_process.py`
  - VLM worker and process loop with FCFS short-window batching and producer-side prefix lifetime retention.
- `gr00t/serving/va_split/ae_process.py`
  - AE worker and process loop with step-level continuous batching.
- `gr00t/serving/va_split/runtime.py`
  - `LocalVASplitRuntime` for CPU tests and `ProcessVASplitRuntime` for real serving.
- `gr00t/serving/batching.py`
  - Monolithic FCFS batching wrapper/server helper for baseline.
- `scripts/profile_va_split.py`
  - Synthetic workload/profile runner for all four modes.
- `scripts/run_va_split_mps.sh`
  - Launch/profile shell script that manages GPU binding, MPS dirs, logs, and mode-specific arguments.
- `tests/serving/va_split/test_types.py`
- `tests/serving/va_split/test_prefix_feature_pool.py`
- `tests/serving/va_split/test_vlm_process.py`
- `tests/serving/va_split/test_ae_process.py`
- `tests/serving/va_split/test_runtime.py`
- `tests/serving/test_monolithic_batching.py`
- `tests/model/test_gr00t_split_api.py`

Modify:

- `gr00t/model/gr00t_n1.py`
  - Add split model methods.
- `gr00t/model/action_head/flow_matching_action_head.py`
  - Add split action-head helpers for prefix construction, denoise initialization, and one-step denoise.
- `gr00t/model/policy.py`
  - Add optional runtime-based action path without changing default `get_action()` semantics.
- `gr00t/eval/robot.py`
  - Allow using a batching-capable server wrapper for ZMQ mode.
- `gr00t/eval/http_server.py`
  - Optional: expose split/monolithic-batch policy exactly like a normal policy; no HTTP protocol changes required.
- `scripts/inference_service.py`
  - Add CLI flags for `--va-split`, `--monolithic-batch`, scheduler sizes, wait windows, result timeout, and MPS SM percentages.

Do not modify:

- TensorRT deployment scripts in the first pass, except documenting that split mode is PyTorch-only.
- Existing training code.

## Core Data Types

Add `gr00t/model/va_split_types.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.feature_extraction_utils import BatchFeature


@dataclass(slots=True)
class Gr00tPrefixFeature:
    """Reusable GR00T VLM/action-prefix data.

    All tensor fields must have batch dimension 0. Single-request row views
    must preserve batch size 1.
    """

    backbone_features: torch.Tensor
    backbone_attention_mask: torch.Tensor | None
    state_features: torch.Tensor
    embodiment_id: torch.Tensor

    def to_batch_feature(self) -> BatchFeature:
        return BatchFeature(
            data={
                "backbone_features": self.backbone_features,
                "backbone_attention_mask": self.backbone_attention_mask,
            }
        )


@dataclass(slots=True)
class Gr00tDenoiseState:
    x_t: torch.Tensor
    step_idx: torch.Tensor
    num_steps: int
    dt: torch.Tensor
```

Reasoning:

- GR00T does not expose an autoregressive KV cache in the action loop. The reusable prefix is the processed V/L embedding plus state-derived conditioning.
- Include `backbone_attention_mask` for completeness even though current DiT path does not use it consistently. Keeping it preserves future compatibility if attention masking is wired into DiT later.
- Keep `embodiment_id` in prefix because both action encoder and decoder depend on it.

## Split Model API

Modify `gr00t/model/gr00t_n1.py` to add:

```python
@torch.no_grad()
def build_prefix_feature(self, inputs: dict) -> Gr00tPrefixFeature:
    backbone_inputs, action_inputs = self.prepare_input(inputs)
    backbone_outputs = self.backbone(backbone_inputs)
    return self.action_head.build_prefix_feature(backbone_outputs, action_inputs)


@torch.no_grad()
def init_denoise_state(
    self,
    batch_size: int,
    noise: torch.Tensor | None,
    num_steps: int | None = None,
) -> Gr00tDenoiseState:
    return self.action_head.init_denoise_state(batch_size, noise, num_steps)


@torch.no_grad()
def denoise_one_batch(
    self,
    prefix_batch: Gr00tPrefixFeature,
    denoise_batch: Gr00tDenoiseState,
) -> torch.Tensor:
    return self.action_head.denoise_one_batch(prefix_batch, denoise_batch)


@torch.no_grad()
def get_action_from_split(
    self,
    inputs: dict,
    noise: torch.Tensor | None = None,
    num_steps: int | None = None,
) -> BatchFeature:
    prefix = self.build_prefix_feature(inputs)
    state = self.init_denoise_state(prefix.backbone_features.shape[0], noise, num_steps)
    while int(state.step_idx.max().item()) < state.num_steps:
        velocity = self.denoise_one_batch(prefix, state)
        state.x_t = state.x_t + state.dt.view(-1, 1, 1) * velocity
        state.step_idx = state.step_idx + 1
    return BatchFeature(data={"action_pred": state.x_t})
```

Modify `gr00t/model/action_head/flow_matching_action_head.py` to add:

```python
@torch.no_grad()
def build_prefix_feature(
    self,
    backbone_output: BatchFeature,
    action_input: BatchFeature,
) -> Gr00tPrefixFeature:
    backbone_output = self.process_backbone_output(backbone_output)
    return Gr00tPrefixFeature(
        backbone_features=backbone_output.backbone_features,
        backbone_attention_mask=getattr(backbone_output, "backbone_attention_mask", None),
        state_features=self.state_encoder(action_input.state, action_input.embodiment_id),
        embodiment_id=action_input.embodiment_id,
    )


@torch.no_grad()
def init_denoise_state(
    self,
    batch_size: int,
    noise: torch.Tensor | None,
    num_steps: int | None = None,
) -> Gr00tDenoiseState:
    if num_steps is None:
        num_steps = int(self.num_inference_timesteps)
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    device = self.device
    dtype = self.dtype
    if noise is None:
        noise = torch.randn(
            size=(batch_size, self.config.action_horizon, self.config.action_dim),
            dtype=dtype,
            device=device,
        )
    else:
        noise = noise.to(device=device, dtype=dtype)
    return Gr00tDenoiseState(
        x_t=noise,
        step_idx=torch.zeros(batch_size, dtype=torch.int32, device=device),
        num_steps=num_steps,
        dt=torch.full((batch_size,), 1.0 / float(num_steps), dtype=dtype, device=device),
    )


@torch.no_grad()
def denoise_one_batch(
    self,
    prefix_batch: Gr00tPrefixFeature,
    denoise_batch: Gr00tDenoiseState,
) -> torch.Tensor:
    batch_size = denoise_batch.x_t.shape[0]
    t_cont = denoise_batch.step_idx.to(device=denoise_batch.x_t.device, dtype=torch.float32)
    t_cont = t_cont / float(denoise_batch.num_steps)
    timesteps_tensor = (t_cont * self.num_timestep_buckets).long()

    action_features = self.action_encoder(
        denoise_batch.x_t,
        timesteps_tensor,
        prefix_batch.embodiment_id,
    )
    if self.config.add_pos_embed:
        pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=denoise_batch.x_t.device)
        action_features = action_features + self.position_embedding(pos_ids).unsqueeze(0)

    future_tokens = self.future_tokens.weight.unsqueeze(0).expand(batch_size, -1, -1)
    sa_embs = torch.cat((prefix_batch.state_features, future_tokens, action_features), dim=1)
    model_output = self.model(
        hidden_states=sa_embs,
        encoder_hidden_states=prefix_batch.backbone_features,
        timestep=timesteps_tensor,
    )
    pred = self.action_decoder(model_output, prefix_batch.embodiment_id)
    return pred[:, -self.action_horizon :]
```

Acceptance test for this API:

- With fixed `torch.manual_seed(0)` or an explicit `noise` tensor, `model.get_action(inputs)` and `model.get_action_from_split(inputs, noise=noise)` should match within dtype-appropriate tolerance after updating monolithic `get_action()` or tests to use the same explicit noise path.
- If keeping monolithic `get_action()` unchanged, create test helper that reproduces monolithic logic with supplied initial noise and compare against split.

## Queue Protocol

Add `gr00t/serving/va_split/types.py`:

```python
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
class PrefixReady:
    request_id: str
    feature: Gr00tPrefixFeature
    num_steps: int
    sample_kwargs: dict[str, Any]
    timing: dict[str, float] | None = None
    slot_id: int = -1


@dataclass(frozen=True, slots=True)
class ActionResult:
    request_id: str
    actions: Any
    timing: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class ReleaseFeature:
    request_id: str
    slot_id: int


@dataclass(frozen=True, slots=True)
class WorkerError:
    request_id: str | None
    error: str
    traceback: str | None = None


@dataclass(frozen=True, slots=True)
class Shutdown:
    pass
```

Rules:

- `sample_kwargs` initially supports `num_steps` and optional `noise`.
- Batched `noise` shape is `(B, action_horizon, action_dim)`.
- All request ids must release producer-side prefix references after AE finishes or fails.

## Prefix Feature Pool

Implement `gr00t/serving/va_split/prefix_feature_pool.py`.

Requirements:

- Lazy initialize tensor slabs from the first `Gr00tPrefixFeature`.
- Enforce single-row inputs in `put_lane()`.
- Store:
  - `backbone_features`: `(max_lanes, seq_len, hidden)`
  - `backbone_attention_mask`: `(max_lanes, seq_len)` when not `None`
  - `state_features`: `(max_lanes, state_seq_len, input_embedding_dim)`
  - `embodiment_id`: `(max_lanes,)` or `(max_lanes, ...)` matching the model output
- `view_prefix_batch(batch_size)` returns `narrow(0, 0, batch_size)` views, not clones.
- `move_lane(src, dst)` copies the last active lane into the removed lane so the active window stays dense.
- Validate shape, dtype, and device compatibility on every insert.

Unit tests:

- `test_prefix_feature_pool_returns_dense_views`
- `test_prefix_feature_pool_moves_last_lane_into_hole`
- `test_prefix_feature_pool_rejects_shape_dtype_device_changes`
- `test_prefix_feature_pool_rejects_non_single_row_feature`

## VLM Worker And FCFS Batching

Implement `gr00t/serving/va_split/vlm_process.py`.

VLM worker responsibilities:

- Convert request observations into a compatible batched observation tree.
- Call `model.build_prefix_feature(observation)` once per VLM batch.
- Split the batched `Gr00tPrefixFeature` into row views using `narrow(0, row, 1)`.
- Keep producer-side references alive in `live_features` and `live_batches` until `ReleaseFeature` arrives.
- Include timing fields:
  - `vlm_prefix_forward_ms`
  - `vlm_effective_batch`
  - `vlm_request_queue_wait_ms`
  - `vlm_request_transfer_ms`
  - `vlm_queue_wait_ms`

FCFS batching rules:

1. Drain release queue before each scheduling attempt.
2. Non-blocking prefetch already-waiting request messages into an internal backlog.
3. Pick the head request from backlog or queue.
4. Only then start the `max_vlm_wait_ms` clock.
5. While batch has capacity, prefer backlog; only block on the queue for the remaining wait window if backlog is empty.
6. Batch only compatible requests.
7. If the next request is incompatible, push it back to the left side of backlog and stop the batch. Do not skip it to find a compatible later request.
8. If `max_vlm_wait_ms == 0`, do not block for new arrivals.
9. If `max_prefix_slots` is full, push the request back to backlog and sleep briefly until AE releases a slot.

Compatibility key:

- Same observation keys and nested structure.
- Tensor values must have the same batchless shape and dtype.
- Non-tensor values must have the same type and repr.
- `sample_kwargs` keys must match.
- `noise` may differ by row and is concatenated on batch dimension.
- Other tensor kwargs must be equal; non-tensor kwargs must be equal.

Groot-specific stacking:

- Use `torch.cat` for tensor leaves with batch dimension.
- Use `numpy.concatenate` for numpy leaves if VLM worker receives pre-transform observations. Prefer sending normalized tensor observations into split runtime from policy, so VLM worker can mostly stack tensors.
- For language/list leaves, require equality or convert earlier in `Gr00tPolicy.apply_transforms()` before entering runtime.

Tests:

- compatible ready requests batch as `[max_batch_size, remainder]`.
- incompatible prompt/state shapes split into separate VLM batches.
- prefetch happens before wait-window timing.
- live feature capacity blocks VLM until release.
- release drops both row and batch references.

## AE Worker Continuous Batching

Implement `gr00t/serving/va_split/ae_process.py`.

AE worker responsibilities:

- Accept `PrefixReady` only while lane capacity is available.
- Initialize per-request `Gr00tDenoiseState` using `model.init_denoise_state()`.
- Store request state:

```python
@dataclass
class AERequestState:
    request_id: str
    lane_id: int
    source_slot_id: int
    x_t: torch.Tensor
    step_idx: int
    num_steps: int
    dt: torch.Tensor
    started_ns: int
    timing: dict[str, float]
    ae_step_ms: list[float]
    ae_batch_sizes: list[int]
    lane_compact_ms: float = 0.0
```

- Each `step_once()` selects dense lanes `[0:min(active_count, max_ae_batch_size)]`.
- Build a `Gr00tDenoiseState` batch:
  - `x_t = torch.cat(row.x_t)`
  - `step_idx = torch.tensor([...], dtype=torch.int32, device=device)`
  - `dt = torch.stack([...])`
  - `num_steps` must be consistent inside the selected batch for the first implementation. If mixed `num_steps` appears, either split the AE step batch by `num_steps` or change `denoise_one_batch()` to use per-row denominators. Prefer splitting by `num_steps` for simpler equivalence.
- Call `model.denoise_one_batch(prefix_batch, denoise_batch)`.
- Update each row with `x_t = x_t + dt * velocity`.
- When a row reaches `num_steps`, emit `ActionResult`, emit `ReleaseFeature`, and compact lane table.

Tests:

- two ready requests run one AE step as batch size 2.
- `max_ae_batch_size=1` serializes steps while keeping lane pool state correct.
- mixed `num_steps` does not use the wrong denominator.
- add-prefix failure releases producer feature.
- step failure returns `WorkerError` for all active requests and releases all features.

## Runtime

Implement `gr00t/serving/va_split/runtime.py`.

`LocalVASplitRuntime`:

- Runs `VLMWorker` and `AEWorker` in-process for CPU tests.
- Supports:
  - `infer(observation, sample_kwargs) -> ActionResult`
  - `infer_batch(observation, sample_kwargs) -> ActionResult`
- Must release VLM features after AE completion.

`ProcessVASplitRuntime`:

- Starts two child processes with `torch.multiprocessing.get_context(start_method)`.
- Queues:
  - request queue: runtime to VLM
  - prefix queue: VLM to AE
  - result queue: AE to collector thread
  - release queue: AE to VLM
- Defaults:
  - `max_prefix_slots = max_vlm_batch_size * 3`
  - `max_vlm_wait_ms = 1.0`
  - `max_ae_batch_size = 999`
  - `result_timeout_s = 120.0`
  - `start_method = "spawn"`
- `infer_batch()` creates request ids as `batch_id:row` and concatenates returned action rows in original row order.
- `shutdown()` sends `Shutdown`, joins children, terminates children only after join timeout.

Timing aggregation:

- Aggregate average VLM and AE metrics for batched results.
- Preserve:
  - `effective_batch`
  - `policy_effective_batch`
  - `vlm_effective_batch`
  - `ae_effective_batch`
  - `ae_effective_batch_mean`
  - queue/transfer metrics

## Policy Integration

Modify `gr00t/model/policy.py` conservatively.

Add optional constructor arguments:

```python
use_va_split: bool = False
va_split_runtime: object | None = None
va_split_max_ae_batch_size: int = 999
va_split_max_vlm_batch_size: int = 8
va_split_max_vlm_wait_ms: float = 1.0
va_split_max_prefix_slots: int | None = None
va_split_result_timeout_s: float = 120.0
vlm_sm_percent: int = 0
ae_sm_percent: int = 0
```

Rules:

- Default behavior remains exactly current monolithic inference.
- If `use_va_split=True`, build `ProcessVASplitRuntime` after loading metadata/model.
- Add `_get_action_from_normalized_input_split(normalized_input)`:
  - pass normalized tensor input to runtime
  - receive normalized action tensor
  - return same shape/type expected by `_get_unnormalized_action()`
- Add `close()`/`shutdown()` methods that shut down runtime if present.
- Do not require caller changes for output format.

Implementation detail:

- To avoid double-loading model in parent and child, prefer a factory function that constructs a fresh `GR00T_N1_5` from `self.model_path`, applies action horizon adjustment, sets denoising steps, moves to device, and evals.
- If parent still needs metadata/transforms only, do not keep a full model in parent for split mode unless simplicity is needed for the first pass. If first pass keeps parent model, document that memory profile includes an extra model and then remove it in a follow-up task before final profiling.

## Monolithic FCFS Batching Baseline

This is required for fair comparison. GR00T supports batched tensors, but current serving does not aggregate concurrent requests.

Implement `gr00t/serving/batching.py` with a wrapper policy:

```python
class MonolithicBatchingPolicy(BasePolicy):
    def __init__(
        self,
        policy: BasePolicy,
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 1.0,
        result_timeout_s: float = 120.0,
    ):
        ...

    def get_action(self, observations: dict[str, Any]) -> dict[str, Any]:
        ...

    def get_modality_config(self):
        return self._policy.get_modality_config()

    def shutdown(self) -> None:
        ...
```

Design:

- Run a background batching thread inside the server process.
- `get_action()` creates a `BatchingRequest` with id, observation, enqueue timestamp, and a `threading.Event`.
- The batcher thread uses FCFS with `max_wait_ms` and `max_batch_size`.
- Stack observations into one batched observation dict.
- Call the wrapped `Gr00tPolicy.get_action(batched_obs)` once.
- Split output dict row-by-row and unblock each waiting request.
- Preserve strict FCFS: do not skip an incompatible request. If a request cannot batch with the head due to shapes or keys, leave it for the next batch.
- Use exactly the same compatibility key as VLM batching for observation structure. No `sample_kwargs` are needed except denoising steps already stored in policy.

Output splitting:

- For each output array/tensor with leading batch dimension `B`, return row `i` with batch dimension removed, matching current single-request `Gr00tPolicy.get_action()` output.
- Non-array outputs must be equal or copied as-is only if they are metadata; action outputs should be arrays.

Tests:

- `MonolithicBatchingPolicy` batches two compatible requests and calls the wrapped policy once with batch size 2.
- It returns per-request output shapes matching unbatched policy output.
- Incompatible requests are processed in separate calls without reordering.
- Timeout surfaces wrapped policy exceptions to every request in that batch.
- `shutdown()` stops the worker thread.

Why not add batching to `BaseInferenceServer.run()` first:

- The batching concern is policy-specific because only `get_action` can be batched safely. `get_modality_config`, `ping`, and `kill` should remain immediate.
- A wrapper keeps the server protocol unchanged for ZMQ and HTTP.

## Serving CLI

Modify `scripts/inference_service.py`.

Add args:

```python
va_split: bool = False
monolithic_batch: bool = False
max_batch_size: int = 8
max_wait_ms: float = 1.0
va_split_max_ae_batch_size: int = 999
va_split_max_vlm_batch_size: int = 8
va_split_max_vlm_wait_ms: float = 1.0
va_split_max_prefix_slots: int | None = None
result_timeout_s: float = 120.0
ae_sm_percent: int = 0
vlm_sm_percent: int = 0
```

Validation:

- `--va-split` and `--monolithic-batch` are mutually exclusive.
- `--use-tensorrt` with `--va-split` should raise a clear error in the first implementation.
- `--monolithic-batch` can wrap TensorRT later, but first pass should only test PyTorch unless TensorRT behavior is already covered.

Construction:

- Normal:
  - `policy = Gr00tPolicy(...)`
- Baseline FCFS:
  - `policy = MonolithicBatchingPolicy(policy, max_batch_size=args.max_batch_size, max_wait_ms=args.max_wait_ms, result_timeout_s=args.result_timeout_s)`
- Ours split:
  - `policy = Gr00tPolicy(..., use_va_split=True, va_split_max_ae_batch_size=..., va_split_max_vlm_batch_size=..., va_split_max_vlm_wait_ms=..., ...)`

Server protocol remains unchanged:

- ZMQ endpoint: `get_action`
- HTTP endpoint: `POST /act`

## Profiling Script

Create `scripts/profile_va_split.py`.

CLI:

```text
--model-path
--dataset-path
--data-config
--embodiment-tag
--mode {monolithic,monolithic-batch,split-no-mps,split-mps}
--num-requests
--request-rate-hz
--max-inflight
--batch-size
--denoising-steps
--warmup-requests
--timeout-s
--max-ae-batch-size
--max-vlm-batch-size
--max-vlm-wait-ms
--max-prefix-slots
--max-wait-ms
--ae-sm-percent
--vlm-sm-percent
--json-output
--require-mps-env / --no-require-mps-env
```

Behavior:

- Load one sample from `LeRobotSingleDataset`.
- Create request observations by deep-copying sample arrays.
- Warm up with `warmup_requests`.
- Send `num_requests` at `request_rate_hz`, respecting `max_inflight`.
- Use a `ThreadPoolExecutor` to generate concurrent client calls against the policy object in-process for simple profiling. A later network profile can call the ZMQ/HTTP server, but first pass should reduce protocol noise.
- Record:
  - per-request latency ms
  - throughput req/s
  - p50/p90/p95/p99 latency
  - success/error counts
  - mean effective batch fields from `policy_timing` when present
  - CUDA allocated/reserved peak
  - run metadata and scheduler settings
- Save JSON and print a compact summary.

Policy timing:

- For split mode, include runtime timing from `ActionResult`.
- For monolithic-batch mode, `MonolithicBatchingPolicy` should add:
  - `baseline_batch_wait_ms`
  - `baseline_batch_forward_ms`
  - `baseline_effective_batch`
  - `policy_effective_batch`

## MPS Launch Script

Create `scripts/run_va_split_mps.sh`.

Environment variables:

```bash
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-5555}"
MODEL_PATH="${MODEL_PATH:-nvidia/GR00T-N1.5-3B}"
DATA_CONFIG="${DATA_CONFIG:-fourier_gr1_arms_waist}"
EMBODIMENT_TAG="${EMBODIMENT_TAG:-gr1}"
RUN_MODE="${RUN_MODE:-profile}"
PROFILE_MODE="${PROFILE_MODE:-split-mps}"
RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
LOG_ROOT="${LOG_ROOT:-logs/V-A}"
RUN_LOG_DIR="${RUN_LOG_DIR:-${LOG_ROOT}/${RUN_TS}}"
MPS_PIPE_DIR="${MPS_PIPE_DIR:-${RUN_LOG_DIR}/mps-pipe}"
MPS_LOG_DIR="${MPS_LOG_DIR:-${RUN_LOG_DIR}}"
AE_SM_PERCENT="${AE_SM_PERCENT:-0}"
VLM_SM_PERCENT="${VLM_SM_PERCENT:-0}"
MAX_AE_BATCH_SIZE="${MAX_AE_BATCH_SIZE:-999}"
MAX_VLM_BATCH_SIZE="${MAX_VLM_BATCH_SIZE:-8}"
MAX_VLM_WAIT_MS="${MAX_VLM_WAIT_MS:-1.0}"
BASELINE_BATCH_SIZE="${BASELINE_BATCH_SIZE:-8}"
BASELINE_WAIT_MS="${BASELINE_WAIT_MS:-1.0}"
NUM_REQUESTS="${NUM_REQUESTS:-200}"
REQUEST_RATE_HZ="${REQUEST_RATE_HZ:-8}"
MAX_INFLIGHT="${MAX_INFLIGHT:-999}"
DENOISING_STEPS="${DENOISING_STEPS:-4}"
WARMUP_REQUESTS="${WARMUP_REQUESTS:-2}"
TIMEOUT_S="${TIMEOUT_S:-600}"
PYTHON_BIN="${PYTHON_BIN:-python}"
```

Rules:

- Resolve physical GPU to UUID with `nvidia-smi`.
- Export `CUDA_VISIBLE_DEVICES` as UUID when MPS is needed.
- Set `CUDA_MPS_PIPE_DIRECTORY` and `CUDA_MPS_LOG_DIRECTORY` under `RUN_LOG_DIR`.
- Start `nvidia-cuda-mps-control -d` only for `split-mps` or server mode that needs MPS.
- Clean stale MPS pipe files on entry and exit.
- Write `gpu_binding.log`.
- Support:
  - `RUN_MODE=server`
  - `RUN_MODE=profile`
  - `RUN_MODE=smoke`
- Support `PROFILE_MODE=monolithic|monolithic-batch|split-no-mps|split-mps`.

Do not hard-code absolute local paths.

## Task Plan

### Task 1: Add Split Dataclasses

**Files:**
- Create: `gr00t/model/va_split_types.py`
- Test: `tests/model/test_gr00t_split_api.py`

- [ ] **Step 1: Write dataclass tests**

Add tests that instantiate `Gr00tPrefixFeature`, call `to_batch_feature()`, and assert field preservation.

Run:

```bash
pytest tests/model/test_gr00t_split_api.py -v
```

Expected before implementation: import failure for `gr00t.model.va_split_types`.

- [ ] **Step 2: Implement dataclasses**

Create `gr00t/model/va_split_types.py` with the code shown in "Core Data Types".

- [ ] **Step 3: Run tests**

```bash
pytest tests/model/test_gr00t_split_api.py -v
```

Expected: pass.

- [ ] **Step 4: Commit**

```bash
git add gr00t/model/va_split_types.py tests/model/test_gr00t_split_api.py
git commit -m "feat: add gr00t split inference dataclasses"
```

### Task 2: Add Action-Head Split Helpers

**Files:**
- Modify: `gr00t/model/action_head/flow_matching_action_head.py`
- Test: `tests/model/test_gr00t_split_api.py`

- [ ] **Step 1: Add a small fake-action-head test**

Use tiny tensor modules or monkeypatch methods on a `FlowmatchingActionHead`-like object to verify:

- `build_prefix_feature()` stores processed backbone features, state features, and embodiment ids.
- `init_denoise_state(batch_size=2, noise=explicit_noise, num_steps=4)` returns `dt == 0.25`, `step_idx == [0, 0]`, and `x_t == explicit_noise`.
- `denoise_one_batch()` returns a velocity tensor shaped like `x_t`.

Run:

```bash
pytest tests/model/test_gr00t_split_api.py -v
```

Expected before implementation: attribute errors for new methods.

- [ ] **Step 2: Implement helpers**

Add imports:

```python
from gr00t.model.va_split_types import Gr00tDenoiseState, Gr00tPrefixFeature
```

Add the methods shown in "Split Model API" to `FlowmatchingActionHead`.

- [ ] **Step 3: Run tests**

```bash
pytest tests/model/test_gr00t_split_api.py -v
```

Expected: fake helper tests pass.

- [ ] **Step 4: Commit**

```bash
git add gr00t/model/action_head/flow_matching_action_head.py tests/model/test_gr00t_split_api.py
git commit -m "feat: split gr00t action denoise helpers"
```

### Task 3: Add GR00T Model Split API

**Files:**
- Modify: `gr00t/model/gr00t_n1.py`
- Test: `tests/model/test_gr00t_split_api.py`

- [ ] **Step 1: Add model-level equivalence test with fake model parts**

Construct a lightweight `GR00T_N1_5`-like object or monkeypatch an instance so:

- `prepare_input()` returns fake backbone/action `BatchFeature`s.
- `backbone()` returns deterministic `backbone_features`.
- `action_head` split helpers return deterministic velocities.

Assert `get_action_from_split()` loops exactly `num_steps` and returns `BatchFeature(data={"action_pred": ...})`.

- [ ] **Step 2: Implement model methods**

Add imports:

```python
from gr00t.model.va_split_types import Gr00tDenoiseState, Gr00tPrefixFeature
```

Add methods shown in "Split Model API".

- [ ] **Step 3: Run tests**

```bash
pytest tests/model/test_gr00t_split_api.py -v
```

Expected: pass.

- [ ] **Step 4: Commit**

```bash
git add gr00t/model/gr00t_n1.py tests/model/test_gr00t_split_api.py
git commit -m "feat: expose gr00t model split inference api"
```

### Task 4: Implement Prefix Feature Pool

**Files:**
- Create: `gr00t/serving/va_split/__init__.py`
- Create: `gr00t/serving/va_split/prefix_feature_pool.py`
- Test: `tests/serving/va_split/test_prefix_feature_pool.py`

- [ ] **Step 1: Write pool tests**

Use `Gr00tPrefixFeature` tensors:

```python
def _feature(fill: float) -> Gr00tPrefixFeature:
    return Gr00tPrefixFeature(
        backbone_features=torch.full((1, 3, 4), fill),
        backbone_attention_mask=torch.ones(1, 3, dtype=torch.bool),
        state_features=torch.full((1, 2, 4), fill + 10),
        embodiment_id=torch.tensor([1], dtype=torch.long),
    )
```

Assert dense views, view mutation visibility, lane move, and validation failures.

- [ ] **Step 2: Implement pool**

Implement `PrefixFeatureLanePool` with:

```python
put_lane(lane_id: int, feature: Gr00tPrefixFeature) -> None
move_lane(src_lane: int, dst_lane: int) -> None
view_prefix_batch(batch_size: int) -> Gr00tPrefixFeature
```

- [ ] **Step 3: Run tests**

```bash
pytest tests/serving/va_split/test_prefix_feature_pool.py -v
```

Expected: pass.

- [ ] **Step 4: Commit**

```bash
git add gr00t/serving/va_split tests/serving/va_split/test_prefix_feature_pool.py
git commit -m "feat: add gr00t prefix feature lane pool"
```

### Task 5: Implement Split Message Types And Timing Helpers

**Files:**
- Create: `gr00t/serving/va_split/types.py`
- Create: `gr00t/serving/va_split/timing.py`
- Test: `tests/serving/va_split/test_types.py`

- [ ] **Step 1: Write tests**

Assert dataclasses are importable and timing helper computes queue wait and transfer from enqueue/get timestamps.

- [ ] **Step 2: Implement files**

Use the protocol shown in "Queue Protocol".

Timing helper API:

```python
def timed_queue_get(q, *args, **kwargs):
    start_ns = time.monotonic_ns()
    item = q.get(*args, **kwargs)
    end_ns = time.monotonic_ns()
    return item, start_ns, end_ns


def queue_wait_and_transfer_ms(enqueue_ns, get_start_ns, get_end_ns) -> tuple[float, float]:
    if enqueue_ns is None or get_start_ns is None or get_end_ns is None:
        return 0.0, 0.0
    return (
        max(0.0, (float(get_start_ns) - float(enqueue_ns)) / 1_000_000),
        max(0.0, (float(get_end_ns) - float(get_start_ns)) / 1_000_000),
    )


def synchronize_cuda_if_needed(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)
```

- [ ] **Step 3: Run tests**

```bash
pytest tests/serving/va_split/test_types.py -v
```

Expected: pass.

- [ ] **Step 4: Commit**

```bash
git add gr00t/serving/va_split/types.py gr00t/serving/va_split/timing.py tests/serving/va_split/test_types.py
git commit -m "feat: add va split queue protocol"
```

### Task 6: Implement VLM Worker

**Files:**
- Create: `gr00t/serving/va_split/vlm_process.py`
- Test: `tests/serving/va_split/test_vlm_process.py`

- [ ] **Step 1: Write VLM worker tests**

Use a fake model:

```python
class FakeVLMModel:
    def __init__(self):
        self.batch_sizes = []

    def build_prefix_feature(self, observation):
        batch_size = int(observation["state"].shape[0])
        self.batch_sizes.append(batch_size)
        return Gr00tPrefixFeature(
            backbone_features=torch.ones(batch_size, 3, 4),
            backbone_attention_mask=torch.ones(batch_size, 3, dtype=torch.bool),
            state_features=observation["state"].reshape(batch_size, 1, -1).float(),
            embodiment_id=torch.zeros(batch_size, dtype=torch.long),
        )
```

Test FCFS batching, incompatible split, row-view shapes, live feature release, and capacity deferral.

- [ ] **Step 2: Implement VLMWorker**

Implement:

```python
class VLMWorker:
    def handle_request(self, request: RequestEnvelope) -> PrefixReady: ...
    def handle_batch(self, requests: list[RequestEnvelope]) -> list[PrefixReady]: ...
    def handle_batch_request(self, request: BatchRequestEnvelope) -> list[PrefixReady]: ...
    def release(self, release: ReleaseFeature) -> None: ...
```

Use helper functions:

```python
_stack_request_observations(...)
_stack_request_sample_kwargs(...)
_prefix_feature_row_view(...)
_request_compatibility_key(...)
```

- [ ] **Step 3: Implement VLMProcess queue loop**

Implement `run()`, release draining, backlog prefetch, FCFS wait-window collection, and error propagation.

- [ ] **Step 4: Run tests**

```bash
pytest tests/serving/va_split/test_vlm_process.py -v
```

Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add gr00t/serving/va_split/vlm_process.py tests/serving/va_split/test_vlm_process.py
git commit -m "feat: add gr00t va split vlm scheduler"
```

### Task 7: Implement AE Worker

**Files:**
- Create: `gr00t/serving/va_split/ae_process.py`
- Test: `tests/serving/va_split/test_ae_process.py`

- [ ] **Step 1: Write AE worker tests**

Use fake model:

```python
class FakeAEModel:
    def __init__(self):
        self.batch_sizes = []

    def init_denoise_state(self, batch_size, noise, num_steps):
        if noise is None:
            noise = torch.zeros(batch_size, 2, 1)
        return Gr00tDenoiseState(
            x_t=noise,
            step_idx=torch.zeros(batch_size, dtype=torch.int32),
            num_steps=num_steps,
            dt=torch.full((batch_size,), 1.0 / num_steps),
        )

    def denoise_one_batch(self, prefix_batch, denoise_batch):
        self.batch_sizes.append(denoise_batch.x_t.shape[0])
        return torch.ones_like(denoise_batch.x_t)
```

Expected with `noise=0`, `num_steps=2`: final action is `torch.ones(1, 2, 1)`.

- [ ] **Step 2: Implement AEWorker**

Implement lane admission, dense lane selection, one-step batching, completion, release, and compaction.

- [ ] **Step 3: Implement AEProcess**

Implement queue draining and result/release emission.

- [ ] **Step 4: Run tests**

```bash
pytest tests/serving/va_split/test_ae_process.py -v
```

Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add gr00t/serving/va_split/ae_process.py tests/serving/va_split/test_ae_process.py
git commit -m "feat: add gr00t va split ae continuous batching"
```

### Task 8: Implement Split Runtime

**Files:**
- Create: `gr00t/serving/va_split/runtime.py`
- Modify: `gr00t/serving/va_split/__init__.py`
- Test: `tests/serving/va_split/test_runtime.py`

- [ ] **Step 1: Write runtime tests**

Test:

- local runtime runs VLM then AE and releases feature.
- local runtime `infer_batch()` builds prefix once and returns original row order.
- process runtime result collector records result queue timing.

- [ ] **Step 2: Implement local runtime**

Implement `LocalVASplitRuntime` with in-process workers.

- [ ] **Step 3: Implement process runtime**

Implement process startup, collector thread, `infer()`, `infer_batch()`, `_combine_ordered_results()`, `shutdown()`.

- [ ] **Step 4: Run tests**

```bash
pytest tests/serving/va_split/test_runtime.py -v
```

Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add gr00t/serving/va_split/runtime.py gr00t/serving/va_split/__init__.py tests/serving/va_split/test_runtime.py
git commit -m "feat: add gr00t va split runtime"
```

### Task 9: Integrate Split Runtime Into Policy

**Files:**
- Modify: `gr00t/model/policy.py`
- Test: `tests/model/test_gr00t_split_api.py`

- [ ] **Step 1: Write policy tests with fake runtime**

Use a fake runtime returning `ActionResult(actions=torch.zeros(B, H, D))`. Assert:

- default `Gr00tPolicy` path is unchanged when split disabled.
- split path calls runtime with normalized batch input.
- unapply/squeeze behavior matches current `get_action()` output shape.
- `shutdown()` calls runtime shutdown.

- [ ] **Step 2: Implement policy options**

Add constructor options and split dispatch in `_get_action_from_normalized_input()`.

- [ ] **Step 3: Run tests**

```bash
pytest tests/model/test_gr00t_split_api.py -v
```

Expected: pass.

- [ ] **Step 4: Commit**

```bash
git add gr00t/model/policy.py tests/model/test_gr00t_split_api.py
git commit -m "feat: route gr00t policy through va split runtime"
```

### Task 10: Implement Monolithic FCFS Batching Baseline

**Files:**
- Create: `gr00t/serving/batching.py`
- Test: `tests/serving/test_monolithic_batching.py`

- [ ] **Step 1: Write baseline batching tests**

Create a fake policy:

```python
class FakePolicy:
    def __init__(self):
        self.batch_sizes = []

    def get_action(self, obs):
        batch_size = obs["state"].shape[0]
        self.batch_sizes.append(batch_size)
        return {"action.test": np.arange(batch_size)[:, None]}

    def get_modality_config(self):
        return {"action": object()}
```

Test two concurrent `get_action()` calls batch into one wrapped call when compatible.

- [ ] **Step 2: Implement wrapper**

Implement `MonolithicBatchingPolicy` as described above.

- [ ] **Step 3: Add timing**

Each per-request result should include optional `"policy_timing"` fields if the action dict can carry them without breaking current output use:

```python
{
    "baseline_batch_wait_ms": ...,
    "baseline_batch_forward_ms": ...,
    "baseline_effective_batch": ...,
    "policy_effective_batch": ...,
}
```

If mixing timing into action dict is too invasive, store timing in a wrapper-private side channel used only by `scripts/profile_va_split.py`.

- [ ] **Step 4: Run tests**

```bash
pytest tests/serving/test_monolithic_batching.py -v
```

Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add gr00t/serving/batching.py tests/serving/test_monolithic_batching.py
git commit -m "feat: add monolithic fcfs batching baseline"
```

### Task 11: Wire Serving CLI

**Files:**
- Modify: `scripts/inference_service.py`
- Modify: `gr00t/eval/robot.py` only if server lifecycle needs clean shutdown hooks.
- Test: add assertions to `tests/serving/test_monolithic_batching.py` or create `tests/serving/test_inference_service_args.py`

- [ ] **Step 1: Add CLI validation tests**

Assert:

- `--va-split --monolithic-batch` is rejected.
- `--va-split --use-tensorrt` is rejected.
- baseline wrapper is selected when `--monolithic-batch` is true.

- [ ] **Step 2: Add args and policy construction**

Implement args listed in "Serving CLI".

- [ ] **Step 3: Run tests**

```bash
pytest tests/serving/test_monolithic_batching.py tests/serving/test_inference_service_args.py -v
```

Expected: pass.

- [ ] **Step 4: Smoke command**

```bash
python scripts/inference_service.py --server --monolithic-batch --max-batch-size 2 --max-wait-ms 1.0 --denoising-steps 1
```

Expected: server starts. Stop it after verifying startup.

- [ ] **Step 5: Commit**

```bash
git add scripts/inference_service.py gr00t/eval/robot.py tests/serving
git commit -m "feat: expose va split and batching serving modes"
```

### Task 12: Add Profile Runner

**Files:**
- Create: `scripts/profile_va_split.py`
- Test: `tests/serving/va_split/test_profile_script.py`

- [ ] **Step 1: Write script tests**

Test argument parsing and summary metric calculation without loading the real model.

- [ ] **Step 2: Implement profile runner**

Implement CLI and workload behavior from "Profiling Script".

- [ ] **Step 3: Run tests**

```bash
pytest tests/serving/va_split/test_profile_script.py -v
```

Expected: pass.

- [ ] **Step 4: Run CPU/fake smoke if supported**

If the script has a fake mode for tests:

```bash
python scripts/profile_va_split.py --mode monolithic --num-requests 2 --request-rate-hz 1 --max-inflight 1 --denoising-steps 1 --json-output /tmp/gr00t_profile_smoke.json
```

Expected: JSON output exists and includes latency summary.

- [ ] **Step 5: Commit**

```bash
git add scripts/profile_va_split.py tests/serving/va_split/test_profile_script.py
git commit -m "feat: add va split profile runner"
```

### Task 13: Add MPS Launch Script

**Files:**
- Create: `scripts/run_va_split_mps.sh`
- Test: `tests/serving/va_split/test_run_va_split_mps_script.py`

- [ ] **Step 1: Write shell script tests**

Test by reading script text:

- no absolute local paths.
- supports all four profile modes.
- exports UUID-based `CUDA_VISIBLE_DEVICES`.
- defines `MPS_PIPE_DIR` and `MPS_LOG_DIR`.
- passes split and baseline scheduler args to profile runner.

- [ ] **Step 2: Implement script**

Implement the shell behavior described in "MPS Launch Script".

- [ ] **Step 3: Run tests**

```bash
pytest tests/serving/va_split/test_run_va_split_mps_script.py -v
```

Expected: pass.

- [ ] **Step 4: Commit**

```bash
git add scripts/run_va_split_mps.sh tests/serving/va_split/test_run_va_split_mps_script.py
git commit -m "feat: add va split mps launcher"
```

### Task 14: Real Model Equivalence And Profiling

**Files:**
- Test: `tests/model/test_gr00t_split_api.py`
- Existing useful scripts: `tests/V-A/measure_load_vram.py`, `tests/V-A/measure_pytorch_infer_vram.py`

- [ ] **Step 1: Add real checkpoint equivalence test guarded by env**

Skip unless `GR00T_TEST_MODEL_PATH` is set and CUDA is available.

Test:

```bash
GR00T_TEST_MODEL_PATH=/path/to/local/model pytest tests/model/test_gr00t_split_api.py::test_real_gr00t_split_matches_monolithic_with_fixed_noise -v
```

Expected: pass within bfloat16 tolerance.

- [ ] **Step 2: Run unit test suite**

```bash
pytest tests/model/test_gr00t_split_api.py tests/serving/test_monolithic_batching.py tests/serving/va_split -v
```

Expected: pass.

- [ ] **Step 3: Run profile smoke**

```bash
RUN_MODE=smoke PROFILE_MODE=monolithic-batch scripts/run_va_split_mps.sh
RUN_MODE=smoke PROFILE_MODE=split-no-mps scripts/run_va_split_mps.sh
```

Expected: both produce JSON logs under `logs/V-A/<timestamp>/`.

- [ ] **Step 4: Run MPS smoke**

```bash
RUN_MODE=smoke PROFILE_MODE=split-mps scripts/run_va_split_mps.sh
```

Expected:

- MPS control/server logs are created.
- profile JSON includes split timing fields.
- no worker timeout.

- [ ] **Step 5: Commit**

```bash
git add tests/model/test_gr00t_split_api.py
git commit -m "test: verify gr00t split inference equivalence"
```

## Implementation Notes And Pitfalls

- Keep all cross-process tensor payloads as tensor views where possible. Avoid cloning prefix features unless lane-pool copy is required.
- The first prefix pool may copy VLM output into AE slabs. That is acceptable for first correctness, but profile memory should track `prefix_lane_ingest_ms` and peak VRAM. A later optimization can remove the extra AE copy by sharing VLM-owned CUDA IPC storage directly.
- Producer-side VLM feature lifetime is mandatory. CUDA IPC can outlive Python message objects only if the producer keeps storage referenced until AE releases it.
- Do not let VLM batching wait to fill the batch. The wait window is only for newly arriving requests after all already-waiting backlog has been consumed.
- Do not compare `split-mps` only against `monolithic` single-request serving. Use `monolithic-batch` as the fair service-level baseline.
- Keep `max_ae_batch_size` high by default because AE continuous batching should be limited by active lanes and memory, not by the VLM batch size.
- If mixed `num_steps` matters in real workloads, either group AE step batches by `num_steps` or make `Gr00tDenoiseState` carry per-row `num_steps`. The first pass should reject or group mixed `num_steps`, not silently use the first row's denominator for every row.
- In `FlowmatchingActionHead.denoise_one_batch()`, preserve dtype/device of `x_t` and model params. Avoid accidental CPU tensors for `dt`, `step_idx`, or positional ids.
- If `torch.autocast(device_type="cuda", dtype=torch.bfloat16)` is needed for split runtime, apply it around model calls in worker processes, not just in the parent policy.

## Final Acceptance Criteria

- Existing `Gr00tPolicy.get_action()` still works with no new flags.
- `--monolithic-batch` runs a one-model FCFS batched baseline with unchanged client protocol.
- `--va-split` runs VLM and AE worker processes and returns the same action dict format as normal policy.
- CPU fake-model unit tests cover scheduler semantics without loading GR00T N1.5.
- CUDA real-model equivalence test can compare monolithic and split outputs with fixed noise.
- `scripts/profile_va_split.py` can produce comparable JSON for `monolithic`, `monolithic-batch`, `split-no-mps`, and `split-mps`.
- `scripts/run_va_split_mps.sh` contains no absolute local paths and writes logs under repo-relative `logs/V-A` by default.
