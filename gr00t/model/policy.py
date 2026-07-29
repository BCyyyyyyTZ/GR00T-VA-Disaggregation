# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import json
import contextlib
import functools
from abc import ABC, abstractmethod
from pathlib import Path
import threading
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError

from gr00t.data.dataset import ModalityConfig
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.schema import DatasetMetadata
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.model.gr00t_n1 import GR00T_N1_5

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


def _prepare_gr00t_policy_model(
    model_path: str,
    device: Union[int, str],
    modality_config: Dict[str, ModalityConfig],
    denoising_steps: Optional[int],
    pytorch_compile_mode: str | None = None,
    compile_va_split_api: bool = False,
):
    model = GR00T_N1_5.from_pretrained(model_path, torch_dtype=COMPUTE_DTYPE)
    model.eval()
    _resize_action_head_for_modality(model, modality_config)
    if denoising_steps is not None and hasattr(model.action_head, "num_inference_timesteps"):
        model.action_head.num_inference_timesteps = denoising_steps
    model.to(device=device)  # type: ignore
    _compile_gr00t_policy_model(
        model,
        pytorch_compile_mode=pytorch_compile_mode,
        compile_va_split_api=compile_va_split_api,
    )
    return model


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

    target_names = (
        ("build_prefix_feature", "denoise_one_batch")
        if compile_va_split_api
        else ("get_action",)
    )
    print(
        "Policy: Enabling torch.compile for "
        f"{', '.join(target_names)} (mode={compile_mode}, dynamic=True)"
    )
    for target_name in target_names:
        setattr(
            model,
            target_name,
            torch.compile(getattr(model, target_name), mode=compile_mode, dynamic=True),
        )


def _resize_action_head_for_modality(model, modality_config: Dict[str, ModalityConfig]) -> None:
    expected_action_horizon = len(modality_config["action"].delta_indices)
    if expected_action_horizon == model.action_head.config.action_horizon:
        return
    print(
        f"Policy: Recreating action head with action_horizon {expected_action_horizon} "
        f"(was {model.action_head.config.action_horizon})"
    )
    new_action_head_config = model.action_head.config
    new_action_head_config.action_horizon = expected_action_horizon

    from gr00t.model.action_head.flow_matching_action_head import FlowmatchingActionHead

    new_action_head = FlowmatchingActionHead(new_action_head_config)
    new_action_head.load_state_dict(model.action_head.state_dict(), strict=False)
    model.action_head = new_action_head
    model.config.action_horizon = expected_action_horizon
    model.action_horizon = expected_action_horizon
    model.config.action_head_cfg["action_horizon"] = expected_action_horizon


class BasePolicy(ABC):
    @abstractmethod
    def get_action(self, observations: Dict[str, Any]) -> Dict[str, Any]:
        """
        Abstract method to get the action for a given state.

        Args:
            observations: The observations from the environment.

        Returns:
            The action to take in the environment in dictionary format.
        """
        raise NotImplementedError

    @abstractmethod
    def get_modality_config(self) -> Dict[str, ModalityConfig]:
        """
        Return the modality config of the policy.
        """
        raise NotImplementedError


class Gr00tPolicy(BasePolicy):
    """
    A wrapper for Gr00t model checkpoints that handles loading the model, applying transforms,
    making predictions, and unapplying transforms. This loads some custom configs, stats
    and metadata related to the model checkpoints used
    in the Gr00t model.
    """

    def __init__(
        self,
        model_path: str,
        embodiment_tag: Union[str, EmbodimentTag],
        modality_config: Dict[str, ModalityConfig],
        modality_transform: ComposedModalityTransform,
        denoising_steps: Optional[int] = None,
        device: Union[int, str] = "cuda" if torch.cuda.is_available() else "cpu",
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
        """
        Initialize the Gr00tPolicy.

        Args:
            model_path (str): Path to the model checkpoint directory or the huggingface hub id.
            modality_config (Dict[str, ModalityConfig]): The modality config for the model.
            modality_transform (ComposedModalityTransform): The modality transform for the model.
            embodiment_tag (Union[str, EmbodimentTag]): The embodiment tag for the model.
            denoising_steps: Number of denoising steps to use for the action head.
            device (Union[int, str]): Device to run the model on.
        """
        try:
            # NOTE(YL) this returns the local path to the model which is normally
            # saved in ~/.cache/huggingface/hub/
            model_path = snapshot_download(model_path, repo_type="model")
            # HFValidationError, RepositoryNotFoundError
        except (HFValidationError, RepositoryNotFoundError):
            print(
                f"Model not found or avail in the huggingface hub. Loading from local path: {model_path}"
            )

        self._modality_config = modality_config
        self._modality_transform = modality_transform
        self._modality_transform.eval()  # set this to eval mode
        self.model_path = Path(model_path)
        self.device = device
        self._denoising_steps = denoising_steps
        self._use_va_split = use_va_split
        self._pytorch_compile_mode = normalize_pytorch_compile_mode(pytorch_compile_mode)
        self._va_split_runtime = va_split_runtime
        self._last_policy_timing = threading.local()

        # Convert string embodiment tag to EmbodimentTag enum if needed
        if isinstance(embodiment_tag, str):
            self.embodiment_tag = EmbodimentTag(embodiment_tag)
        else:
            self.embodiment_tag = embodiment_tag

        self.model = None
        if not self._use_va_split:
            self._load_model(model_path)
        # Load transforms
        self._load_metadata(self.model_path / "experiment_cfg")
        # Load horizons
        self._load_horizons()

        if denoising_steps is not None and self.model is not None:
            if hasattr(self.model, "action_head") and hasattr(
                self.model.action_head, "num_inference_timesteps"
            ):
                self.model.action_head.num_inference_timesteps = denoising_steps
                print(f"Set action denoising steps to {denoising_steps}")
        if self._use_va_split and self._va_split_runtime is None:
            from gr00t.serving.va_split.runtime import ProcessVASplitRuntime

            self._va_split_runtime = ProcessVASplitRuntime(
                model_factory=functools.partial(
                    _prepare_gr00t_policy_model,
                    str(self.model_path),
                    self.device,
                    self._modality_config,
                    denoising_steps,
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

    def apply_transforms(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply transforms to the observation.

        Args:
            obs (Dict[str, Any]): The observation to transform.

        Returns:
            Dict[str, Any]: The transformed observation.
        """
        # Ensure correct dimensions before applying transforms
        return self._modality_transform(obs)

    def unapply_transforms(self, action: Dict[str, Any]) -> Dict[str, Any]:
        """
        Unapply transforms to the action.

        Args:
            action (Dict[str, Any]): The action to unapply transforms to.

        Returns:
            Dict[str, Any]: The untransformed action.
        """
        return self._modality_transform.unapply(action)

    def get_action(self, observations: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make a prediction with the model.
        Args:
            obs (Dict[str, Any]): The observation to make a prediction for.

        e.g. obs = {
            "video.<>": np.ndarray,  # (T, H, W, C)
            "state.<>": np.ndarray, # (T, D)
            "annotation.<>": np.ndarray, # (T, )
        }

        or with batched input:
        e.g. obs = {
            "video.<>": np.ndarray,, # (B, T, H, W, C)
            "state.<>": np.ndarray, # (B, T, D)
            "annotation.<>": np.ndarray, # (B, T, )
        }

        Returns:
            Dict[str, Any]: The predicted action.
        """
        # Create a copy to avoid mutating input
        obs_copy = observations.copy()

        is_batch = self._check_state_is_batched(obs_copy)
        if not is_batch:
            obs_copy = unsqueeze_dict_values(obs_copy)

        # Convert to numpy arrays
        for k, v in obs_copy.items():
            if not isinstance(v, np.ndarray):
                obs_copy[k] = np.array(v)

        normalized_input = self.apply_transforms(obs_copy)
        normalized_action = self._get_action_from_normalized_input(
            normalized_input,
            is_batch=is_batch,
        )
        unnormalized_action = self._get_unnormalized_action(normalized_action)

        if not is_batch:
            unnormalized_action = squeeze_dict_values(unnormalized_action)
        return unnormalized_action

    def _get_action_from_normalized_input(
        self,
        normalized_input: Dict[str, Any],
        *,
        is_batch: bool = True,
    ) -> torch.Tensor:
        if self._use_va_split:
            return self._get_action_from_normalized_input_split(
                normalized_input,
                is_batch=is_batch,
            )
        # Set up autocast context if needed
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=COMPUTE_DTYPE)
            if str(self.device).startswith("cuda")
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), autocast_context:
            assert self.model is not None
            model_pred = self.model.get_action(normalized_input)

        normalized_action = model_pred["action_pred"].float()
        return normalized_action

    def _get_action_from_normalized_input_split(
        self,
        normalized_input: Dict[str, Any],
        *,
        is_batch: bool,
    ) -> torch.Tensor:
        if self._va_split_runtime is None:
            raise RuntimeError("VA split runtime is not initialized")
        sample_kwargs = {}
        if self._denoising_steps is not None:
            sample_kwargs["num_steps"] = int(self._denoising_steps)
        if is_batch:
            runtime_result = self._va_split_runtime.infer_batch(normalized_input, sample_kwargs)
        else:
            runtime_result = self._va_split_runtime.infer(normalized_input, sample_kwargs)
        self._last_policy_timing.value = dict(runtime_result.timing or {})
        return runtime_result.actions.float()

    def _get_unnormalized_action(self, normalized_action: torch.Tensor) -> Dict[str, Any]:
        return self.unapply_transforms({"action": normalized_action.cpu()})

    def get_modality_config(self) -> Dict[str, ModalityConfig]:
        """
        Get the modality config for the model, overrides the base class method
        """
        return self._modality_config

    @property
    def modality_config(self) -> Dict[str, ModalityConfig]:
        return self._modality_config

    @property
    def modality_transform(self) -> ComposedModalityTransform:
        return self._modality_transform

    @property
    def video_delta_indices(self) -> np.ndarray:
        """Get the video delta indices."""
        return self._video_delta_indices

    @property
    def state_delta_indices(self) -> np.ndarray | None:
        """Get the state delta indices."""
        return self._state_delta_indices

    @property
    def denoising_steps(self) -> int:
        """Get the number of denoising steps."""
        if self.model is not None:
            return self.model.action_head.num_inference_timesteps
        if self._denoising_steps is None:
            raise RuntimeError("denoising_steps is unavailable before split worker model load")
        return int(self._denoising_steps)

    @denoising_steps.setter
    def denoising_steps(self, value: int):
        """Set the number of denoising steps."""
        self._denoising_steps = int(value)
        if self.model is not None:
            self.model.action_head.num_inference_timesteps = value

    def _check_state_is_batched(self, obs: Dict[str, Any]) -> bool:
        for k, v in obs.items():
            if "state" in k and len(v.shape) < 3:  # (B, Time, Dim)
                return False
        return True

    def _load_model(self, model_path):
        self.model = _prepare_gr00t_policy_model(
            str(model_path),
            self.device,
            self._modality_config,
            self._denoising_steps,
            self._pytorch_compile_mode,
            False,
        )

    def _load_metadata(self, exp_cfg_dir: Path):
        """Load the transforms for the model."""
        # Load metadata for normalization stats
        metadata_path = exp_cfg_dir / "metadata.json"
        with open(metadata_path, "r") as f:
            metadatas = json.load(f)

        # Get metadata for the specific embodiment
        metadata_dict = metadatas.get(self.embodiment_tag.value)
        if metadata_dict is None:
            raise ValueError(
                f"No metadata found for embodiment tag: {self.embodiment_tag.value}",
                f"make sure the metadata.json file is present at {metadata_path}",
            )

        metadata = DatasetMetadata.model_validate(metadata_dict)

        self._modality_transform.set_metadata(metadata)
        self.metadata = metadata

    def _load_horizons(self):
        """Load the horizons needed for the model."""
        # Get modality configs
        # Video horizons
        self._video_delta_indices = np.array(self._modality_config["video"].delta_indices)
        self._assert_delta_indices(self._video_delta_indices)
        self._video_horizon = len(self._video_delta_indices)
        # State horizons (if used)
        if "state" in self._modality_config:
            self._state_delta_indices = np.array(self._modality_config["state"].delta_indices)
            self._assert_delta_indices(self._state_delta_indices)
            self._state_horizon = len(self._state_delta_indices)
        else:
            self._state_horizon = None
            self._state_delta_indices = None

    def _assert_delta_indices(self, delta_indices: np.ndarray):
        """Assert that the delta indices are valid."""
        # All delta indices should be non-positive because there's no way to get the future observations
        assert np.all(delta_indices <= 0), f"{delta_indices=}"
        # The last delta index should be 0 because it doesn't make sense to not use the latest observation
        assert delta_indices[-1] == 0, f"{delta_indices=}"
        if len(delta_indices) > 1:
            # The step is consistent
            assert np.all(
                np.diff(delta_indices) == delta_indices[1] - delta_indices[0]
            ), f"{delta_indices=}"
            # And the step is positive
            assert (delta_indices[1] - delta_indices[0]) > 0, f"{delta_indices=}"

    def get_last_policy_timing(self) -> dict[str, float]:
        return dict(getattr(self._last_policy_timing, "value", {}))

    def shutdown(self) -> None:
        runtime = self._va_split_runtime
        if runtime is not None and hasattr(runtime, "shutdown"):
            runtime.shutdown()

    def close(self) -> None:
        self.shutdown()


#######################################################################################################


# Helper functions
def unsqueeze_dict_values(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Unsqueeze the values of a dictionary.
    This converts the data to be batched of size 1.
    """
    unsqueezed_data = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            unsqueezed_data[k] = np.expand_dims(v, axis=0)
        elif isinstance(v, list):
            unsqueezed_data[k] = np.expand_dims(np.array(v), axis=0)  # Fixed
        elif isinstance(v, torch.Tensor):
            unsqueezed_data[k] = v.unsqueeze(0)
        else:
            unsqueezed_data[k] = v
    return unsqueezed_data


def squeeze_dict_values(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Squeeze the values of a dictionary. This removes the batch dimension.
    """
    squeezed_data = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            squeezed_data[k] = np.squeeze(v, axis=0)  # Fixed: only remove batch dim
        elif isinstance(v, torch.Tensor):
            squeezed_data[k] = v.squeeze(0)  # Fixed: only remove batch dim
        else:
            squeezed_data[k] = v
    return squeezed_data
