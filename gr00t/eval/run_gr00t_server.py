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

from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import sys
from typing import Literal

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ModalityConfig
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.replay_policy import ReplayPolicy
from gr00t.policy.server_client import PolicyServer
from gr00t.serving.batching import MonolithicBatchingPolicy
import tyro


DEFAULT_MODEL_SERVER_PORT = 5555
DEFAULT_MODEL_PATH = "/data1/miliang/models/GR00T-N1.7-3B"
DEFAULT_EMBODIMENT_TAG = "real_g1_relative_eef_relative_joints"
PYTORCH_COMPILE_MODE = Literal[
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
]


def _load_json_modality_configs(config_path: Path) -> dict[str, ModalityConfig]:
    """Load a JSON file whose values are ModalityConfig field dicts.

    A dataset's ``meta/modality.json`` is a different (data-layout) schema and is
    not accepted here — point such users at a .py config instead of letting the
    ``ModalityConfig(**v)`` unpack raise a bare ``TypeError``.
    """
    with open(config_path, "r") as f:
        raw = json.load(f)
    try:
        return {k: ModalityConfig(**v) for k, v in raw.items()}
    except TypeError as exc:
        raise ValueError(
            f"{config_path} is not a ModalityConfig JSON: each value must hold ModalityConfig "
            f"fields (delta_indices, modality_keys, ...). A dataset's meta/modality.json uses a "
            f"different schema; pass a .py modality config (e.g. examples/SO100/so100_config.py) instead."
        ) from exc


@dataclass
class ServerConfig:
    """Configuration for running the GR00T inference server."""

    # Gr00t policy configs
    model_path: str | None = DEFAULT_MODEL_PATH
    """Path to the model checkpoint directory"""

    embodiment_tag: str = DEFAULT_EMBODIMENT_TAG
    """Embodiment tag (name or value, case-insensitive). Run with --help to see known tags."""

    device: str = "cuda"
    """Device to run the model on"""

    denoising_steps: int | None = 4
    """Number of denoising steps to use for the action head."""

    va_split: bool = False
    """Run the PyTorch VLM-AE split runtime."""

    monolithic_batch: bool = False
    """Wrap the normal monolithic policy with serving-time FCFS batching."""

    max_batch_size: int = 8
    """Maximum batch size for monolithic FCFS batching."""

    max_wait_ms: float = 1.0
    """FCFS wait window for monolithic batching."""

    va_split_max_ae_batch_size: int = 999
    """Maximum AE step batch size for VA split mode."""

    va_split_max_vlm_batch_size: int = 8
    """Maximum VLM prefix batch size for VA split mode."""

    va_split_max_vlm_wait_ms: float = 1.0
    """VLM FCFS wait window for VA split mode."""

    va_split_max_prefix_slots: int | None = None
    """Maximum live prefix slots for VA split mode. Default derives from VLM batch size."""

    result_timeout_s: float = 120.0
    """Timeout for scheduler results."""

    ae_sm_percent: int = 0
    """CUDA MPS active thread percentage for AE worker. 0 clears the limit."""

    vlm_sm_percent: int = 0
    """CUDA MPS active thread percentage for VLM worker. 0 clears the limit."""

    pytorch_compile_mode: PYTORCH_COMPILE_MODE | None = None
    """Optional torch.compile mode for the PyTorch model path."""

    # Replay policy configs
    dataset_path: str | None = None
    """Path to the dataset for replay trajectory"""

    modality_config_path: str | None = None
    """Path to the modality configuration file"""

    execution_horizon: int | None = None
    """Policy execution horizon during inference. Required when --dataset-path is set (ReplayPolicy)."""

    # Server configs
    host: str = "0.0.0.0"
    """Host address for the server"""

    port: int = DEFAULT_MODEL_SERVER_PORT
    """Port number for the server"""

    strict: bool = True
    """Whether to enforce strict input and output validation"""

    use_sim_policy_wrapper: bool = False
    """Whether to use the sim policy wrapper"""


def _validate_config(config: ServerConfig) -> None:
    if config.va_split and config.monolithic_batch:
        raise ValueError("--va-split and --monolithic-batch are mutually exclusive")
    if config.max_batch_size <= 0:
        raise ValueError("--max-batch-size must be positive")
    if config.max_wait_ms < 0:
        raise ValueError("--max-wait-ms must be non-negative")
    if config.va_split_max_ae_batch_size <= 0:
        raise ValueError("--va-split-max-ae-batch-size must be positive")
    if config.va_split_max_vlm_batch_size <= 0:
        raise ValueError("--va-split-max-vlm-batch-size must be positive")
    if config.va_split_max_vlm_wait_ms < 0:
        raise ValueError("--va-split-max-vlm-wait-ms must be non-negative")
    if config.result_timeout_s <= 0:
        raise ValueError("--result-timeout-s must be positive")


def main(config: ServerConfig):
    _validate_config(config)
    config.embodiment_tag = EmbodimentTag.resolve(config.embodiment_tag)
    print("Starting GR00T inference server...")
    print(f"  Embodiment tag: {config.embodiment_tag}")
    print(f"  Model path: {config.model_path}")
    print(f"  Device: {config.device}")
    print(f"  Host: {config.host}")
    print(f"  Port: {config.port}")
    print(f"  VA split: {config.va_split}")
    print(f"  Monolithic batching: {config.monolithic_batch}")
    print(f"  torch.compile: {config.pytorch_compile_mode or 'disabled'}")

    # Create and start the server
    if config.model_path is not None:
        # check if the model path exists
        if config.model_path.startswith("/") and not os.path.exists(config.model_path):
            raise FileNotFoundError(f"Model path {config.model_path} does not exist")
        policy = Gr00tPolicy(
            embodiment_tag=config.embodiment_tag,
            model_path=config.model_path,
            device=config.device,
            strict=config.strict,
            denoising_steps=config.denoising_steps,
            use_va_split=config.va_split,
            va_split_max_ae_batch_size=config.va_split_max_ae_batch_size,
            va_split_max_vlm_batch_size=config.va_split_max_vlm_batch_size,
            va_split_max_vlm_wait_ms=config.va_split_max_vlm_wait_ms,
            va_split_max_prefix_slots=config.va_split_max_prefix_slots,
            va_split_result_timeout_s=config.result_timeout_s,
            ae_sm_percent=config.ae_sm_percent,
            vlm_sm_percent=config.vlm_sm_percent,
            pytorch_compile_mode=config.pytorch_compile_mode,
        )
    elif config.dataset_path is not None:
        if config.execution_horizon is None:
            raise ValueError(
                "--execution-horizon is required when --dataset-path is set "
                "(ReplayPolicy needs a positive integer to advance episodes)."
            )
        if config.execution_horizon <= 0:
            raise ValueError(
                f"--execution-horizon must be positive; got {config.execution_horizon}."
            )

        modality_configs: dict[str, ModalityConfig] | None = None
        if config.modality_config_path is not None:
            config_path = Path(config.modality_config_path)
            if config_path.suffix == ".py":
                # The .py file is expected to call register_modality_config()
                # as an import side-effect; resolution falls through to
                # MODALITY_CONFIGS below.
                sys.path.append(str(config_path.parent))
                importlib.import_module(config_path.stem)
                print(f"Loaded modality config: {config_path}")
            elif config_path.suffix == ".json":
                modality_configs = _load_json_modality_configs(config_path)
            else:
                raise ValueError(
                    f"Unsupported modality config format: {config_path.suffix}. Use .py or .json"
                )

        # For .py configs (or no config path), look up from the registry
        if modality_configs is None:
            from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS

            modality_configs = MODALITY_CONFIGS.get(config.embodiment_tag.value)
            if modality_configs is None:
                raise ValueError(
                    f"No built-in modality config for embodiment tag "
                    f"'{config.embodiment_tag.name}' (value='{config.embodiment_tag.value}'). "
                    f"Available tags: {sorted(MODALITY_CONFIGS.keys())}. "
                    f"Please provide --modality-config-path (JSON or .py) "
                    f"when using this tag with ReplayPolicy."
                )
        policy = ReplayPolicy(
            dataset_path=config.dataset_path,
            modality_configs=modality_configs,
            execution_horizon=config.execution_horizon,
            strict=config.strict,
        )
    else:
        raise ValueError("Either model_path or dataset_path must be provided")

    # Apply sim policy wrapper if needed
    if config.use_sim_policy_wrapper:
        from gr00t.policy.gr00t_policy import Gr00tSimPolicyWrapper

        policy = Gr00tSimPolicyWrapper(policy)

    if config.monolithic_batch:
        policy = MonolithicBatchingPolicy(
            policy,
            max_batch_size=config.max_batch_size,
            max_wait_ms=config.max_wait_ms,
            result_timeout_s=config.result_timeout_s,
        )

    with PolicyServer(
        policy=policy,
        host=config.host,
        port=config.port,
    ) as server:
        try:
            server.run()
        except KeyboardInterrupt:
            print("\nShutting down server...")
        finally:
            if hasattr(policy, "shutdown"):
                policy.shutdown()


if __name__ == "__main__":
    config = tyro.cli(ServerConfig)
    main(config)
