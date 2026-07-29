from __future__ import annotations

from pathlib import Path


def test_run_va_split_mps_script_has_expected_modes_and_no_local_absolute_paths():
    text = Path("scripts/run_va_split_mps.sh").read_text(encoding="utf-8")

    assert "/data1/" not in text
    assert "monolithic|monolithic-batch|split-no-mps|split-mps" in text
    assert "CUDA_VISIBLE_DEVICES=\"${GPU_UUID}\"" in text
    assert "MPS_PIPE_DIR" in text
    assert "MPS_LOG_DIR" in text
    assert "PYTORCH_COMPILE_MODE" in text
    assert "append_pytorch_compile_mode_arg" in text
    assert "--pytorch-compile-mode" in text
    assert "--max-ae-batch-size" in text
    assert "--max-vlm-batch-size" in text
    assert "--max-wait-ms" in text
