# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gr00t Policy implementation for inference.

This module provides the core policy classes for running Gr00t models:
- Gr00tPolicy: Base policy class for model inference
- Gr00tSimPolicyWrapper: Wrapper for compatibility with existing Gr00t simulation environments
"""

import copy
import functools
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from gr00t.data.embodiment_tags import FINETUNE_ONLY_TAGS, POSTTRAIN_TAGS, EmbodimentTag
from gr00t.data.interfaces import BaseProcessor
from gr00t.data.types import MessageType, ModalityConfig, VLAStepData
from gr00t.serving.va_split.runtime import ProcessVASplitRuntime

from .policy import BasePolicy, PolicyWrapper


def _rec_to_dtype(x: Any, dtype: torch.dtype) -> Any:
    """Recursively convert all floating point tensors in a nested structure to the given dtype.

    Args:
        x: Input data structure (tensor, dict, list, or other)
        dtype: Target torch dtype for floating point tensors

    Returns:
        Data structure with floating point tensors converted to target dtype

    Warning:
        Non-floating point tensors will be left as is.
    """
    if isinstance(x, torch.Tensor) and torch.is_floating_point(x):
        return x.to(dtype=dtype)
    # Handle dict-like objects (tianshou.BatchFeature is not dict but has items() method)
    elif isinstance(x, dict) or hasattr(x, "items"):
        return {k: _rec_to_dtype(v, dtype) for k, v in x.items()}  # type: ignore
    elif isinstance(x, list):
        return [_rec_to_dtype(v, dtype) for v in x]
    else:
        return x


def _expand_observation_batch(observation: dict[str, Any], batch_size: int) -> dict[str, Any]:
    """Repeat a B=1 nested observation along the batch axis to ``batch_size``."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if batch_size == 1:
        return copy.deepcopy(observation)

    def expand(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        if torch.is_tensor(value):
            return torch.cat([value] * batch_size, dim=0)
        if isinstance(value, np.ndarray):
            return np.concatenate([value] * batch_size, axis=0)
        if isinstance(value, list):
            return list(value) * batch_size
        if isinstance(value, tuple):
            return tuple(item for _ in range(batch_size) for item in value)
        return copy.deepcopy(value)

    return expand(observation)


def _sim_language_batch_to_sequence(value: Any) -> Any:
    """Normalize sim language batches while preserving validation semantics."""
    if isinstance(value, np.ndarray):
        return value.reshape(-1).tolist()
    if isinstance(value, str):
        return [value]
    return value


def _batched_input_size(value: Any) -> int:
    for leaf in _iter_leaves(value):
        shape = getattr(leaf, "shape", None)
        if shape is not None and len(shape) > 0:
            return int(shape[0])
    raise ValueError("Cannot infer normalized input batch size")


def _iter_leaves(value: Any):
    if isinstance(value, dict) or hasattr(value, "items"):
        for child in value.values():
            yield from _iter_leaves(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _iter_leaves(child)
    else:
        yield value


COMPUTE_DTYPE = torch.bfloat16
PYTORCH_COMPILE_MODES = frozenset(
    {
        "default",
        "reduce-overhead",
        "max-autotune",
        "max-autotune-no-cudagraphs",
    }
)


def _mps_env_updates(sm_percent: int) -> dict[str, str | None]:
    if sm_percent > 0:
        return {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(sm_percent)}
    return {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": None}


def normalize_pytorch_compile_mode(pytorch_compile_mode: str | None) -> str | None:
    if pytorch_compile_mode is None:
        return None
    mode = str(pytorch_compile_mode).strip()
    if mode.lower() in {"", "none", "null", "off", "false"}:
        return None
    if mode not in PYTORCH_COMPILE_MODES:
        valid_modes = ", ".join(sorted(PYTORCH_COMPILE_MODES))
        raise ValueError(
            f"Unsupported torch.compile mode {pytorch_compile_mode!r}; "
            f"expected one of: {valid_modes}"
        )
    return mode


def _ensure_dynamo_cache_size_limit(min_entries: int) -> None:
    """Raise Dynamo's specialization cache so static-shape warmups are retained.

    ``dynamic=False`` creates one compiled graph per batch size. Dynamo's default
    ``cache_size_limit`` is 8, which silently drops later shapes back to eager when
    warming more than 8 sizes (e.g. B=1..20).
    """
    if min_entries <= 0:
        return
    if not hasattr(torch, "_dynamo"):
        return
    current = int(torch._dynamo.config.cache_size_limit)
    if current >= min_entries:
        return
    torch._dynamo.config.cache_size_limit = int(min_entries)
    print(f"Policy: torch._dynamo.config.cache_size_limit={min_entries} (was {current})")


def _compile_gr00t_policy_model(
    model,
    *,
    pytorch_compile_mode: str | None,
    compile_va_split_api: bool,
) -> None:
    compile_mode = normalize_pytorch_compile_mode(pytorch_compile_mode)
    if compile_mode is None:
        return
    if not hasattr(torch, "compile"):
        raise RuntimeError("torch.compile is unavailable in this PyTorch build")

    # Optional: reduce graph-breaks from .item() in FA2 vision attn under compile.
    # Driven by TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS (set via run_va_split_mps.sh).
    capture_scalar = os.environ.get("TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS", "").strip().lower()
    if capture_scalar in {"1", "true", "on", "yes"}:
        torch._dynamo.config.capture_scalar_outputs = True
        print("Policy: torch._dynamo.config.capture_scalar_outputs=True")
    elif capture_scalar in {"0", "false", "off", "no"}:
        torch._dynamo.config.capture_scalar_outputs = False
        print("Policy: torch._dynamo.config.capture_scalar_outputs=False")

    # Keep one compiled graph per warmup batch size (profile warms B=1..20 by default).
    cache_limit = int(os.environ.get("GR00T_DYNAMO_CACHE_SIZE_LIMIT", "32"))
    _ensure_dynamo_cache_size_limit(cache_limit)

    if compile_va_split_api:
        # VA-split AE worker: compile the single-step CB primitive.
        if hasattr(model, "action_head") and hasattr(model.action_head, "denoise_one_batch"):
            target_owner = model.action_head
            target_name = "denoise_one_batch"
            target_label = "action_head.denoise_one_batch"
        elif hasattr(model, "denoise_one_batch"):
            target_owner = model
            target_name = "denoise_one_batch"
            target_label = "denoise_one_batch"
        else:
            raise RuntimeError("Cannot enable torch.compile: model has no AE denoise_one_batch API")
        print(
            "Policy: Enabling torch.compile for "
            f"{target_label} (mode={compile_mode}, dynamic=False); "
            "N1.7 VLM build_prefix_feature stays uncompiled and only receives basic warmup"
        )
        setattr(
            target_owner,
            target_name,
            torch.compile(getattr(target_owner, target_name), mode=compile_mode, dynamic=False),
        )
        # Monolithic get_action_with_features can optionally reuse this compiled step API;
        # VA-split AE calls denoise_one_batch directly either way.
        setattr(target_owner, "_use_compiled_denoise_path", True)
        return

    # Monolithic baseline: compile the full AE diffusion loop (inline VLM-features →
    # action×num_steps) without redirecting through denoise_one_batch×N.
    if hasattr(model, "action_head") and hasattr(model.action_head, "get_action_with_features"):
        target_owner = model.action_head
        target_name = "get_action_with_features"
        target_label = "action_head.get_action_with_features"
    elif hasattr(model, "get_action_with_features"):
        target_owner = model
        target_name = "get_action_with_features"
        target_label = "get_action_with_features"
    else:
        raise RuntimeError(
            "Cannot enable torch.compile for monolithic path: "
            "model has no get_action_with_features API"
        )
    print(
        "Policy: Enabling torch.compile for "
        f"{target_label} (mode={compile_mode}, dynamic=False); "
        "keeps inline AE×N loop (does not use denoise_one_batch); "
        "N1.7 VLM/backbone stays uncompiled"
    )
    setattr(
        target_owner,
        target_name,
        torch.compile(getattr(target_owner, target_name), mode=compile_mode, dynamic=False),
    )
    setattr(target_owner, "_use_compiled_denoise_path", False)


def _prepare_gr00t_policy_model(
    model_path: str,
    device: Any,
    denoising_steps: int | None,
    pytorch_compile_mode: str | None = None,
    compile_va_split_api: bool = False,
):
    import gr00t.model  # noqa: F401

    model = AutoModel.from_pretrained(model_path)
    model.eval()
    if denoising_steps is not None and hasattr(model, "action_head") and hasattr(
        model.action_head, "num_inference_timesteps"
    ):
        model.action_head.num_inference_timesteps = denoising_steps
    model.to(device=device, dtype=COMPUTE_DTYPE)
    _compile_gr00t_policy_model(
        model,
        pytorch_compile_mode=pytorch_compile_mode,
        compile_va_split_api=compile_va_split_api,
    )
    return model


class Gr00tPolicy(BasePolicy):
    """Core policy class for Gr00t model inference.

    This policy handles the end-to-end inference pipeline:
    1. Validates input observations
    2. Processes observations with pretrained VLA processor
    3. Runs model inference
    4. Decodes and returns actions

    The policy expects observations with specific modalities (video, state, language)
    and returns actions in the format defined by the model's modality configuration.
    """

    def __init__(
        self,
        embodiment_tag: EmbodimentTag | str,
        model_path: str,
        *,
        device: int | str,
        strict: bool = True,
        denoising_steps: int | None = None,
        use_va_split: bool = False,
        va_split_runtime: object | None = None,
        va_split_max_ae_batch_size: int = 999,
        va_split_max_vlm_batch_size: int = 8,
        va_split_max_vlm_wait_ms: float = 1.0,
        va_split_max_prefix_slots: int | None = None,
        va_split_result_timeout_s: float = 120.0,
        vlm_sm_percent: int = 0,
        ae_sm_percent: int = 0,
        pytorch_compile_mode: str | None = None,
    ):
        """Initialize the Gr00t Policy.

        Args:
            embodiment_tag: The embodiment tag defining the robot/environment type.
                Accepts an EmbodimentTag enum or a string (resolved case-insensitively).
            model_path: Path to the pretrained model checkpoint directory
            device: Device to run the model on (e.g., 'cuda:0', 0, 'cpu')
            strict: Whether to enforce strict input validation (default: True)
        """
        # Import this to register all models.
        import gr00t.model  # noqa: F401

        super().__init__(strict=strict)
        if isinstance(embodiment_tag, str):
            embodiment_tag = EmbodimentTag.resolve(embodiment_tag)
        model_dir = Path(model_path)
        self.model_path = model_dir
        self.device = f"cuda:{device}" if isinstance(device, int) else str(device)
        self.embodiment_tag = embodiment_tag
        self._use_va_split = use_va_split
        self._pytorch_compile_mode = normalize_pytorch_compile_mode(pytorch_compile_mode)
        self._va_split_runtime = va_split_runtime
        self._last_policy_timing = threading.local()
        self._denoising_steps = denoising_steps

        self.model = None
        if not self._use_va_split:
            self._load_model(
                model_dir,
                denoising_steps=denoising_steps,
            )

        # Load the processor for input/output transformation.
        # Training saves processor files under a "processor/" subdirectory, but
        # AutoProcessor expects them at the model root.  Fall back to the
        # subdirectory when the root lacks a processor_config.json.
        processor_dir = (
            model_dir / "processor"
            if (model_dir / "processor").is_dir()
            and not (model_dir / "processor_config.json").exists()
            else model_dir
        )
        self.processor: BaseProcessor = AutoProcessor.from_pretrained(processor_dir)
        self.processor.eval()

        # Store embodiment-specific configurations
        all_modality_configs = self.processor.get_modality_configs()
        if self.embodiment_tag.value not in all_modality_configs:
            # Map raw checkpoint tag values to user-friendly enum names where possible.
            supported_lines = []
            for tag_value in sorted(all_modality_configs.keys()):
                enum_name = EmbodimentTag.reverse_lookup(tag_value)
                if enum_name != tag_value:
                    supported_lines.append(f"  {enum_name:30s} (--embodiment-tag {enum_name})")
                else:
                    supported_lines.append(f"  {tag_value:30s} (internal, no public enum)")
            supported_str = "\n".join(supported_lines)

            hint = ""
            if self.embodiment_tag in POSTTRAIN_TAGS:
                hint = (
                    f"\n\nHint: '{self.embodiment_tag.name}' is a posttrain tag that requires "
                    f"a finetuned checkpoint, not the base model. "
                    f"See the example READMEs for how to finetune and download checkpoints."
                )
            elif self.embodiment_tag in FINETUNE_ONLY_TAGS:
                hint = (
                    f"\n\nHint: '{self.embodiment_tag.name}' is for finetuning custom robots. "
                    f"Use it with launch_finetune.py, not with the base model directly."
                )

            raise ValueError(
                f"Embodiment tag '{self.embodiment_tag.name}' "
                f"(value='{self.embodiment_tag.value}') is not supported "
                f"by this checkpoint.\n\n"
                f"Supported tags in this checkpoint:\n{supported_str}"
                f"{hint}"
            )
        self.modality_configs = {
            k: v
            for k, v in all_modality_configs[self.embodiment_tag.value].items()
            if k != "rl_info"
        }
        self.collate_fn = self.processor.collator

        # Extract and validate language configuration
        # Some embodiments (e.g. OXE_DROID) define multiple language keys for
        # training-time augmentation (paraphrases). At inference we only use the first key.
        language_keys = self.modality_configs["language"].modality_keys
        language_delta_indices = self.modality_configs["language"].delta_indices
        assert len(language_keys) >= 1, "At least one language key is required"
        assert len(language_delta_indices) == 1, "Only one language delta index is supported"
        self.language_key = language_keys[0]
        if self._use_va_split and self._va_split_runtime is None:
            self._va_split_runtime = ProcessVASplitRuntime(
                model_factory=functools.partial(
                    _prepare_gr00t_policy_model,
                    str(self.model_path),
                    self.device,
                    self._denoising_steps,
                    None,
                    True,
                ),
                vlm_model_factory=functools.partial(
                    _prepare_gr00t_policy_model,
                    str(self.model_path),
                    self.device,
                    self._denoising_steps,
                    None,
                    True,
                ),
                ae_model_factory=functools.partial(
                    _prepare_gr00t_policy_model,
                    str(self.model_path),
                    self.device,
                    self._denoising_steps,
                    self._pytorch_compile_mode,
                    True,
                ),
                device=str(self.device),
                max_ae_batch_size=va_split_max_ae_batch_size,
                max_vlm_batch_size=va_split_max_vlm_batch_size,
                max_vlm_wait_ms=va_split_max_vlm_wait_ms,
                max_prefix_slots=va_split_max_prefix_slots,
                result_timeout_s=va_split_result_timeout_s,
                vlm_env_updates=_mps_env_updates(vlm_sm_percent),
                ae_env_updates=_mps_env_updates(ae_sm_percent),
            )

    def _unbatch_observation(self, value: dict[str, Any]) -> list[dict[str, Any]]:
        """Unbatch a batched observation into a list of single observations.

        Args:
            value: Batched observation with shape (B, ...) for each modality

        Returns:
            List of B observations, each with the batch dimension removed
        """
        unbatched_obs = []
        # Infer batch size from the first video key
        batch_size = value["video"][list(value["video"].keys())[0]].shape[0]

        # Split each modality along the batch dimension
        for i in range(batch_size):
            unbatched_value = {
                "video": {k: v[i] for k, v in value["video"].items()},
                "state": {k: v[i] for k, v in value["state"].items()},
                "language": {k: v[i] for k, v in value["language"].items()},
            }
            unbatched_obs.append(unbatched_value)
        return unbatched_obs

    def _to_vla_step_data(self, observation: dict[str, Any]) -> VLAStepData:
        """Convert a single observation into a VLAStepData object for processing.

        Args:
            observation: Single observation dict with video, state, and language

        Returns:
            VLAStepData object ready for processor input
        """
        return VLAStepData(
            images=observation["video"],
            states=observation["state"],
            actions={},  # No ground truth actions during inference
            text=observation["language"][self.language_key][0],
            embodiment=self.embodiment_tag,
        )

    def check_observation(self, observation: dict[str, Any]) -> None:
        """Validate that the observation has the correct structure and types.

        This method ensures that all required modalities are present and that their
        data types, shapes, and dimensions match the model's expectations.

        Expected observation structure:
            - video: dict[str, np.ndarray[np.uint8, (B, T, H, W, C)]]
                - B: batch size
                - T: temporal horizon (number of frames)
                - H, W: image height and width
                - C: number of channels (must be 3 for RGB)
            - state: dict[str, np.ndarray[np.float32, (B, T, D)]]
                - B: batch size
                - T: temporal horizon (number of state observations)
                - D: state dimension
            - language: dict[str, list[list[str]]]
                - Shape: (B, T) where each element is a string
                - T: temporal horizon (typically 1 for language)

        Args:
            observation: Dictionary containing video, state, and language modalities

        Raises:
            AssertionError: If any validation check fails
        """
        # Check that observation contains all required top-level modality keys
        for modality in ["video", "state", "language"]:
            assert modality in observation, f"Observation must contain a '{modality}' key"
            assert isinstance(observation[modality], dict), (
                f"Observation '{modality}' must be a dictionary. Got {type(observation[modality])}: {observation[modality]}"
            )

        # Track batch size across modalities to ensure consistency
        bs = -1

        # ===== VIDEO VALIDATION =====
        # Validate each video stream defined in the modality config
        for video_key in self.modality_configs["video"].modality_keys:
            assert video_key in observation["video"], (
                f"Video key '{video_key}' must be in observation"
            )

            # Set or verify batch size consistency across all video keys
            if bs == -1:
                bs = len(observation["video"][video_key])
            else:
                assert len(observation["video"][video_key]) == bs, (
                    f"Video key '{video_key}' must have batch size {bs}. Got {len(observation['video'][video_key])}"
                )

            batched_video = observation["video"][video_key]

            # Verify data type is numpy array
            assert isinstance(batched_video, np.ndarray), (
                f"Video key '{video_key}' must be a numpy array. Got {type(batched_video)}"
            )

            # Verify dtype is uint8 (standard for image data, range 0-255)
            assert batched_video.dtype == np.uint8, (
                f"Video key '{video_key}' must be a numpy array of type np.uint8. Got {batched_video.dtype}"
            )

            # Verify shape has 5 dimensions: (B, T, H, W, C)
            assert batched_video.ndim == 5, (
                f"Video key '{video_key}' must be a numpy array of shape (B, T, H, W, C), got {batched_video.shape}"
            )

            # Verify temporal dimension matches the expected horizon from config
            assert batched_video.shape[1] == len(self.modality_configs["video"].delta_indices), (
                f"Video key '{video_key}'s horizon must be {len(self.modality_configs['video'].delta_indices)}. Got {batched_video.shape[1]}"
            )

            # Verify channel dimension is 3 (RGB images)
            assert batched_video.shape[-1] == 3, (
                f"Video key '{video_key}'s channel 'C' must be 3. Got {batched_video.shape[-1]}"
            )

        # ===== STATE VALIDATION =====
        # Validate each state stream defined in the modality config
        for state_key in self.modality_configs["state"].modality_keys:
            # Check that the expected state key exists in the observation
            # (must happen before indexing — see video validation above)
            assert state_key in observation["state"], (
                f"State key '{state_key}' must be in observation"
            )

            # Set or verify batch size consistency across all state keys
            if bs == -1:
                bs = len(observation["state"][state_key])
            else:
                assert len(observation["state"][state_key]) == bs, (
                    f"State key '{state_key}' must have batch size {bs}. Got {len(observation['state'][state_key])}"
                )

            batched_state = observation["state"][state_key]

            # Verify data type is numpy array
            assert isinstance(batched_state, np.ndarray), (
                f"State key '{state_key}' must be a numpy array. Got {type(batched_state)}"
            )

            # Verify dtype is float32 (standard for continuous state values)
            assert batched_state.dtype == np.float32, (
                f"State key '{state_key}' must be a numpy array of type np.float32. Got {batched_state.dtype}"
            )

            # Verify shape has 3 dimensions: (B, T, D)
            assert batched_state.ndim == 3, (
                f"State key '{state_key}' must be a numpy array of shape (B, T, D), got {batched_state.shape}"
            )

            # Verify temporal dimension matches the expected horizon from config
            assert batched_state.shape[1] == len(self.modality_configs["state"].delta_indices), (
                f"State key '{state_key}'s horizon must be {len(self.modality_configs['state'].delta_indices)}. Got {batched_state.shape[1]}"
            )

        # ===== LANGUAGE VALIDATION =====
        # Validate each language stream defined in the modality config
        for language_key in self.modality_configs["language"].modality_keys:
            # Check that the expected language key exists in the observation
            # (must happen before indexing — see video validation above)
            assert language_key in observation["language"], (
                f"Language key '{language_key}' must be in observation"
            )

            # Set or verify batch size consistency (language uses len instead of .shape)
            if bs == -1:
                bs = len(observation["language"][language_key])
            else:
                assert len(observation["language"][language_key]) == bs, (
                    f"Language key '{language_key}' must have batch size {bs}. Got {len(observation['language'][language_key])}"
                )

            batched_language: list[list[str]] = observation["language"][language_key]

            # Verify outer structure is a list (batch dimension)
            assert isinstance(batched_language, list), (
                f"Language key '{language_key}' must be a list. Got {type(batched_language)}"
            )

            # Validate each batch item
            for batch_item in batched_language:
                # Verify temporal dimension matches expected horizon
                assert len(batch_item) == len(self.modality_configs["language"].delta_indices), (
                    f"Language key '{language_key}'s horizon must be {len(self.modality_configs['language'].delta_indices)}. Got {len(batched_language)}"
                )

                # Verify inner structure is also a list (temporal dimension)
                assert isinstance(batch_item, list), (
                    f"Language batch item must be a list. Got {type(batch_item)}"
                )

                # Current implementation expects exactly one language instruction per timestep
                assert len(batch_item) == 1, (
                    f"Language batch item must have exactly one item. Got {len(batch_item)}"
                )

                # Verify the instruction itself is a string
                assert isinstance(batch_item[0], str), (
                    f"Language batch item must be a string. Got {type(batch_item[0])}"
                )

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Internal method to compute actions from observations.

        Pipeline:
        1. Unbatch observations into individual samples
        2. Convert each to VLAStepData and process
        3. Collate into model input batch
        4. Run model inference
        5. Decode and unnormalize actions

        Args:
            observation: Batched observation dictionary
            options: Optional parameters (currently unused)

        Returns:
            Tuple of (actions_dict, info_dict)
        """
        # Step 1: Split batched observation into individual observations
        unbatched_observations = self._unbatch_observation(observation)
        processed_inputs = []
        self._last_policy_timing.value = {}

        # Step 2: Process each observation through the VLA processor
        states = []
        for obs in unbatched_observations:
            vla_step_data = self._to_vla_step_data(obs)
            states.append(vla_step_data.states)  # dict[str, np.ndarray[np.float32, (T, D)]]
            messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
            processed_inputs.append(self.processor(messages))

        # Step 3: Collate processed inputs into a single batch for model
        collated_inputs = self.collate_fn(processed_inputs)
        collated_inputs = _rec_to_dtype(collated_inputs, dtype=torch.bfloat16)

        # Step 4: Run model inference to predict actions
        if self._use_va_split:
            normalized_action = self._get_action_from_normalized_input_split(
                collated_inputs["inputs"], options
            )
        else:
            with torch.inference_mode():
                assert self.model is not None
                model_pred = self.model.get_action(collated_inputs["inputs"], options)
            normalized_action = model_pred["action_pred"].float()

        # Step 5: Decode actions from normalized space back to physical units
        batched_states = {}
        for k in self.modality_configs["state"].modality_keys:
            batched_states[k] = np.stack([s[k] for s in states], axis=0)  # (B, T, D)
        unnormalized_action = self.processor.decode_action(
            normalized_action.cpu().numpy(), self.embodiment_tag, batched_states
        )

        # Cast all actions to float32 for consistency
        casted_action = {
            key: value.astype(np.float32) for key, value in unnormalized_action.items()
        }
        return casted_action, {}

    def check_action(self, action: dict[str, Any]) -> None:
        """Validate that the action has the correct structure and types.

        This method ensures that all required action keys are present and that their
        data types, shapes, and dimensions match the model's action space.

        Expected action structure:
            - action: dict[str, np.ndarray[np.float32, (B, T, D)]]
                - B: batch size
                - T: action horizon (number of future action steps)
                - D: action dimension (e.g., joint positions, velocities, gripper state)

        Args:
            action: Dictionary containing action arrays for each action key

        Raises:
            AssertionError: If any validation check fails
        """
        # Validate each action key defined in the modality config
        for action_key in self.modality_configs["action"].modality_keys:
            # Check that the expected action key exists
            assert action_key in action, f"Action key '{action_key}' must be in action"

            action_arr = action[action_key]

            # Verify data type is numpy array
            assert isinstance(action_arr, np.ndarray), (
                f"Action key '{action_key}' must be a numpy array. Got {type(action_arr)}"
            )

            # Verify dtype is float32 (standard for continuous actions)
            assert action_arr.dtype == np.float32, (
                f"Action key '{action_key}' must be a numpy array of type np.float32. Got {action_arr.dtype}"
            )

            # Verify shape has 3 dimensions: (B, T, D)
            assert action_arr.ndim == 3, (
                f"Action key '{action_key}' must be a numpy array of shape (B, T, D), got {action_arr.shape}"
            )

            # Verify action horizon matches the expected temporal dimension from config
            assert action_arr.shape[1] == len(self.modality_configs["action"].delta_indices), (
                f"Action key '{action_key}'s horizon must be {len(self.modality_configs['action'].delta_indices)}. Got {action_arr.shape[1]}"
            )

    def get_modality_config(self) -> dict[str, ModalityConfig]:
        return self.modality_configs

    def get_last_policy_timing(self) -> dict[str, float]:
        return dict(getattr(self._last_policy_timing, "value", {}))

    @property
    def denoising_steps(self) -> int:
        if self.model is not None and hasattr(self.model, "action_head") and hasattr(
            self.model.action_head, "num_inference_timesteps"
        ):
            return int(self.model.action_head.num_inference_timesteps)
        if self._denoising_steps is None:
            raise RuntimeError("denoising_steps is unavailable before split worker model load")
        return int(self._denoising_steps)

    @denoising_steps.setter
    def denoising_steps(self, value: int) -> None:
        self._denoising_steps = int(value)
        if self.model is not None and hasattr(self.model, "action_head") and hasattr(
            self.model.action_head, "num_inference_timesteps"
        ):
            self.model.action_head.num_inference_timesteps = int(value)

    def shutdown(self) -> None:
        runtime = self._va_split_runtime
        if runtime is not None and hasattr(runtime, "shutdown"):
            runtime.shutdown()

    def close(self) -> None:
        self.shutdown()

    def _load_model(self, model_dir: Path, denoising_steps: int | None) -> None:
        self.model = _prepare_gr00t_policy_model(
            str(model_dir),
            self.device,
            denoising_steps,
            self._pytorch_compile_mode,
            False,
        )

    def _get_action_from_normalized_input_split(
        self,
        normalized_input: dict[str, Any],
        options: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        if self._va_split_runtime is None:
            raise RuntimeError("VA split runtime is not initialized")
        sample_kwargs: dict[str, Any] = {}
        if self._denoising_steps is not None:
            sample_kwargs["num_steps"] = int(self._denoising_steps)
        if options:
            sample_kwargs.update({k: v for k, v in options.items() if k == "noise" and v is not None})
        batch_size = _batched_input_size(normalized_input)
        if batch_size <= 0:
            raise ValueError(f"Invalid normalized input batch size {batch_size}")
        if batch_size == 1:
            runtime_result = self._va_split_runtime.infer(normalized_input, sample_kwargs)
        else:
            runtime_result = self._va_split_runtime.infer_batch(normalized_input, sample_kwargs)
        timing = dict(runtime_result.timing or {})
        timing.setdefault("effective_batch", float(batch_size))
        timing.setdefault("policy_effective_batch", float(batch_size))
        self._last_policy_timing.value = timing
        return runtime_result.actions.float()

    def warmup_ae_compile_shapes(
        self,
        observation: dict[str, Any],
        batch_plan: tuple[tuple[int, int], ...],
    ) -> dict[str, float]:
        if not batch_plan:
            return {}
        unbatched_observations = self._unbatch_observation(observation)
        if not unbatched_observations:
            return {}

        if self._use_va_split:
            processed_inputs = []
            vla_step_data = self._to_vla_step_data(unbatched_observations[0])
            messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
            processed_inputs.append(self.processor(messages))
            collated_inputs = self.collate_fn(processed_inputs)
            collated_inputs = _rec_to_dtype(collated_inputs, dtype=torch.bfloat16)
            normalized_input = collated_inputs["inputs"]
            sample_kwargs: dict[str, Any] = {}
            if self._denoising_steps is not None:
                sample_kwargs["num_steps"] = int(self._denoising_steps)
            if self._va_split_runtime is None:
                raise RuntimeError("VA split runtime is not initialized")
            timing = self._va_split_runtime.warmup_ae(
                normalized_input,
                sample_kwargs,
                batch_plan,
            )
            self._last_policy_timing.value = dict(timing)
            return dict(timing)

        if self.model is None:
            raise RuntimeError("Model is not loaded")

        # Monolithic compile targets get_action_with_features (inline AE×N), so warm
        # that production path at each batch size — not denoise_one_batch.
        step_times: list[float] = []
        with torch.inference_mode():
            for batch_size, repeats in batch_plan:
                if repeats <= 0:
                    raise ValueError("warmup repeats must be positive")
                batch_obs = _expand_observation_batch(observation, batch_size)
                for _ in range(repeats):
                    start_ns = time.monotonic_ns()
                    self.get_action(copy.deepcopy(batch_obs))
                    if str(self.device).startswith("cuda"):
                        torch.cuda.synchronize()
                    step_times.append((time.monotonic_ns() - start_ns) / 1_000_000)
        timing = {
            "ae_warmup_steps": float(len(step_times)),
            "ae_warmup_step_ms": sum(step_times) / len(step_times) if step_times else 0.0,
        }
        self._last_policy_timing.value = dict(timing)
        return timing

    def warmup_va_split_prefix_slab(self, observation: dict[str, Any]) -> dict[str, float]:
        if not self._use_va_split:
            return {}
        if self._va_split_runtime is None:
            raise RuntimeError("VA split runtime is not initialized")
        unbatched_observations = self._unbatch_observation(observation)
        if not unbatched_observations:
            return {}
        vla_step_data = self._to_vla_step_data(unbatched_observations[0])
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
        processed_inputs = [self.processor(messages)]
        collated_inputs = self.collate_fn(processed_inputs)
        collated_inputs = _rec_to_dtype(collated_inputs, dtype=torch.bfloat16)
        sample_kwargs: dict[str, Any] = {}
        if self._denoising_steps is not None:
            sample_kwargs["num_steps"] = int(self._denoising_steps)
        timing = self._va_split_runtime.init_prefix_slab(
            collated_inputs["inputs"],
            sample_kwargs,
        )
        self._last_policy_timing.value = dict(timing)
        return dict(timing)

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        """Reset the policy to its initial state.

        Args:
            options: Dictionary containing the options for the reset

        Returns:
            Dictionary containing the info after resetting the policy
        """
        return {}


class Gr00tSimPolicyWrapper(PolicyWrapper):
    """Wrapper for Gr00tPolicy to enable compatibility with existing Gr00t simulation environments.

    This wrapper is specifically designed for retro-fitting the Gr00t policy with the current
    Gr00t simulation environment interface. It handles the transformation between the flat
    observation format used by Gr00t sim environments (with keys like 'video.camera_name',
    'state.joint_positions') and the nested format expected by Gr00tPolicy.

    **Important**: If you are using other environments, custom robots, or building new environments,
    you should use `Gr00tPolicy` directly and format your observations according to its interface.
    This wrapper is only needed for compatibility with the existing Gr00t sim infrastructure.

    Key transformations performed by this wrapper:
    - Observation keys: 'video.cam' -> observation['video']['cam']
    - Observation keys: 'state.joints' -> observation['state']['joints']
    - Language keys: 'task' or 'annotation.human.coarse_action' -> observation['language']['task']
    - Action keys: action['joints'] -> 'action.joints'
    """

    def __init__(self, policy: Gr00tPolicy, *, strict: bool = True):
        """Initialize the wrapper around a Gr00tPolicy instance.

        Args:
            policy: The Gr00tPolicy instance to wrap
            strict: Whether to enforce strict validation (default: True)
        """
        super().__init__(policy, strict=strict)
        self.policy: Gr00tPolicy = policy
        assert len(self.policy.modality_configs["language"].delta_indices) == 1, (
            "Only one language delta index is supported"
        )

    def check_observation(self, observation: dict[str, Any]) -> None:
        """Validate observation from Gr00t sim environment format.

        This validation is specific to the flat observation format used by Gr00t sim environments.
        Unlike Gr00tPolicy.check_observation which expects nested dicts, this expects flat keys.

        Expected observation structure (Gr00t sim format):
            - Flat keys like 'video.camera_name': np.ndarray[np.uint8, (B, T, H, W, C)]
            - Flat keys like 'state.state_name': np.ndarray[np.float32, (B, T, D)]
            - Language keys: tuple[str] or list[str] with shape (B,)
                - Key can be 'task' or 'annotation.human.coarse_action' (for DC envs)

        Args:
            observation: Flat observation dictionary from Gr00t sim environment

        Raises:
            AssertionError: If any validation check fails
        """
        modality_configs = self.get_modality_config()

        # ===== VIDEO VALIDATION =====
        # Check video modalities with flat key format: 'video.camera_name'
        for video_key in modality_configs["video"].modality_keys:
            # Construct flat key expected in Gr00t sim environment
            parsed_key = f"video.{video_key}"
            assert parsed_key in observation, f"Video key '{parsed_key}' must be in observation"

            batched_video = observation[parsed_key]

            # Verify data type is numpy array
            assert isinstance(batched_video, np.ndarray), (
                f"Video key '{video_key}' must be a numpy array. Got {type(batched_video)}"
            )

            # Verify dtype is uint8 (standard for image data, range 0-255)
            assert batched_video.dtype == np.uint8, (
                f"Video key '{video_key}' must be a numpy array of type np.uint8. Got {batched_video.dtype}"
            )

            # Verify shape has 5 dimensions: (B, T, H, W, C)
            assert batched_video.ndim == 5, (
                f"Video key '{video_key}' must be a numpy array of shape (B, T, H, W, C), got {batched_video.shape}"
            )

            # Verify temporal dimension matches the expected horizon from config
            assert batched_video.shape[1] == len(modality_configs["video"].delta_indices), (
                f"Video key '{video_key}'s horizon must be {len(modality_configs['video'].delta_indices)}. Got {batched_video.shape[1]}"
            )

            # Verify channel dimension is 3 (RGB images)
            assert batched_video.shape[-1] == 3, (
                f"Video key '{video_key}'s channel 'C' must be 3. Got {batched_video.shape[-1]}"
            )

        # ===== STATE VALIDATION =====
        # Check state modalities with flat key format: 'state.state_name'
        for state_key in modality_configs["state"].modality_keys:
            # Construct flat key expected in Gr00t sim environment
            parsed_key = f"state.{state_key}"
            assert parsed_key in observation, f"State key '{parsed_key}' must be in observation"

            batched_state = observation[parsed_key]

            # Verify data type is numpy array
            assert isinstance(batched_state, np.ndarray), (
                f"State key '{state_key}' must be a numpy array. Got {type(batched_state)}"
            )

            # Verify dtype is float32 (standard for continuous state values)
            assert batched_state.dtype == np.float32, (
                f"State key '{state_key}' must be a numpy array of type np.float32. Got {batched_state.dtype}"
            )

            # Verify shape has 3 dimensions: (B, T, D)
            assert batched_state.ndim == 3, (
                f"State key '{state_key}' must be a numpy array of shape (B, T, D), got {batched_state.shape}"
            )

            # Verify temporal dimension matches the expected horizon from config
            assert batched_state.shape[1] == len(modality_configs["state"].delta_indices), (
                f"State key '{state_key}'s horizon must be {len(modality_configs['state'].delta_indices)}. Got {batched_state.shape[1]}"
            )

        # ===== LANGUAGE VALIDATION =====
        # Check language modalities (special handling for DC environment compatibility)
        for language_key in modality_configs["language"].modality_keys:
            # PATCH: Legacy compatibility for DC environments
            # DC envs use 'annotation.human.coarse_action' instead of 'task'
            if language_key == "task" and "annotation.human.coarse_action" in observation:
                language_key = "annotation.human.coarse_action"
            # /PATCH

            # Check that the expected language key exists
            assert language_key in observation, (
                f"Language key '{language_key}' must be in observation"
            )

            # In Gr00t sim format, language is a tuple of strings (B,)
            batched_language = _sim_language_batch_to_sequence(observation[language_key])

            # Verify outer structure is a tuple (batch dimension)
            assert isinstance(batched_language, (tuple, list)), (
                f"Language key '{language_key}' must be a tuple, list, or numpy array. "
                f"Got {type(observation[language_key])}"
            )
            assert batched_language, f"Language key '{language_key}' must not be empty"

            # Verify each batch item is a string
            assert isinstance(batched_language[0], str), (
                f"Language batch item must be a string. Got {type(batched_language[0])}"
            )

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Transform Gr00t sim observation format and compute actions.

        This method transforms the flat observation format from Gr00t sim environments
        into the nested format expected by Gr00tPolicy, computes actions, and transforms
        them back to the flat format expected by Gr00t sim environments.

        Input format (Gr00t sim):
            - Flat keys: 'video.camera_name', 'state.state_name'
            - Language: tuple[str] (B,)

        Output format (Gr00t sim):
            - Flat keys: 'action.action_name'

        Args:
            observation: Flat observation dictionary from Gr00t sim environment
            options: Optional parameters (currently unused)

        Returns:
            Tuple of (flat_actions_dict, info_dict)
        """
        # Transform flat observation format to nested format expected by Gr00tPolicy
        new_obs = {}
        for modality in ["video", "state", "language"]:
            new_obs[modality] = {}
            for key in self.policy.modality_configs[modality].modality_keys:
                if modality == "language":
                    # PATCH: Legacy compatibility for DC environments
                    if key == "task" and "annotation.human.coarse_action" in observation:
                        parsed_key = "annotation.human.coarse_action"
                    # /PATCH
                    else:
                        parsed_key = key
                else:
                    # Construct flat key (e.g., 'video.camera' or 'state.joints')
                    parsed_key = f"{modality}.{key}"

                arr = observation[parsed_key]

                # Transform to nested format
                if modality == "language":
                    arr = _sim_language_batch_to_sequence(arr)
                    # Convert from tuple[str] or list[str] (B,) to list[list[str]] (B, 1)
                    # Each element becomes a list with one string for temporal dimension
                    new_obs[modality][key] = [[str(item)] for item in arr]
                else:
                    # Video and state arrays are already in correct format (B, T, ...)
                    new_obs[modality][key] = arr

        # Compute actions using the underlying Gr00tPolicy
        action, info = self.policy.get_action(new_obs, options)

        # Transform actions back to flat format for Gr00t sim environment
        # action['joints'] -> 'action.joints'
        return {f"action.{key}": action[key] for key in action}, info

    def check_action(self, action: dict[str, Any]) -> None:
        """Validate action in Gr00t sim environment format.

        This validation is specific to the flat action format used by Gr00t sim environments.
        Unlike Gr00tPolicy.check_action which expects nested dicts, this expects flat keys.

        Expected action structure (Gr00t sim format):
            - Flat keys like 'action.action_name': np.ndarray[np.float32, (B, T, D)]
                - B: batch size
                - T: action horizon (number of future action steps)
                - D: action dimension

        Args:
            action: Flat action dictionary for Gr00t sim environment

        Raises:
            AssertionError: If any validation check fails
        """
        modality_configs = self.get_modality_config()

        # Validate each action key defined in the modality config
        for action_key in modality_configs["action"].modality_keys:
            # Construct flat key expected in Gr00t sim environment (e.g., 'action.joints')
            parsed_key = f"action.{action_key}"
            assert parsed_key in action, f"Action key '{parsed_key}' must be in action"

            action_arr = action[parsed_key]

            # Verify data type is numpy array
            assert isinstance(action_arr, np.ndarray), (
                f"Action key '{action_key}' must be a numpy array. Got {type(action_arr)}"
            )

            # Verify dtype is float32 (standard for continuous actions)
            assert action_arr.dtype == np.float32, (
                f"Action key '{action_key}' must be a numpy array of type np.float32. Got {action_arr.dtype}"
            )

            # Verify shape has 3 dimensions: (B, T, D)
            assert action_arr.ndim == 3, (
                f"Action key '{action_key}' must be a numpy array of shape (B, T, D), got {action_arr.shape}"
            )

            # Verify action horizon matches the expected temporal dimension from config
            assert action_arr.shape[1] == len(modality_configs["action"].delta_indices), (
                f"Action key '{action_key}'s horizon must be {len(modality_configs['action'].delta_indices)}. Got {action_arr.shape[1]}"
            )

    def get_modality_config(self) -> dict[str, ModalityConfig]:
        """Get the modality configuration from the underlying policy.

        Returns:
            Dictionary mapping modality names to their configurations
        """
        return self.policy.get_modality_config()
