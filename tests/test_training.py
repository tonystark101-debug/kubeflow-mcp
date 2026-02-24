"""Unit tests for training tools."""

from __future__ import annotations

from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

from kubeflow_mcp.tools import training


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_fine_tune_success(mock_client_cls: MagicMock) -> None:
    """fine_tune_impl returns success and job_id on success."""
    mock_client = mock_client_cls.return_value
    mock_client.train.return_value = "job-123"

    result = training.fine_tune_impl(
        model="Qwen/Qwen2.5-7B-Instruct",
        dataset="tatsu-lab/alpaca",
        peft_method="lora",
        epochs=3,
        batch_size=4,
        num_nodes=1,
        gpus_per_node=1,
        namespace="ns",
    )

    assert result["success"] is True
    assert result["job_id"] == "job-123"
    assert result["model"].endswith("Qwen2.5-7B-Instruct")
    assert result["dataset"].endswith("alpaca")


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_fine_tune_failure(mock_client_cls: MagicMock) -> None:
    """fine_tune_impl returns error when SDK raises."""
    mock_client = mock_client_cls.return_value
    mock_client.train.side_effect = RuntimeError("boom")

    result = training.fine_tune_impl(
        model="user/model",
        dataset="user/dataset",
    )

    assert result["success"] is False
    assert "error" in result


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_run_custom_training_success(mock_client_cls: MagicMock) -> None:
    """run_custom_training_impl converts script_code to Callable and submits."""
    mock_client = mock_client_cls.return_value
    mock_client.train.return_value = "job-custom"

    script_code = """
def train_fn(learning_rate):
    print(f"Training with LR: {learning_rate}")
"""
    result = training.run_custom_training_impl(
        script_code=script_code,
        func_args={"learning_rate": 0.01},
        num_nodes=2,
        gpus_per_node=2,
        namespace="ns",
    )

    assert result["success"] is True
    assert result["job_id"] == "job-custom"
    assert result["namespace"] == "ns"


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_run_container_job_success(mock_client_cls: MagicMock) -> None:
    """run_container_job_impl submits image and returns job_id."""
    mock_client = mock_client_cls.return_value
    mock_client.train.return_value = "job-container"

    result = training.run_container_job_impl(
        image="ghcr.io/myorg/trainer:v1",
        num_nodes=1,
        gpus_per_node=1,
    )

    assert result["success"] is True
    assert result["job_id"] == "job-container"
    assert result["image"] == "ghcr.io/myorg/trainer:v1"


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_run_container_job_failure(mock_client_cls: MagicMock) -> None:
    """run_container_job_impl returns error when SDK raises."""
    mock_client = mock_client_cls.return_value
    mock_client.train.side_effect = RuntimeError("image pull failed")

    result = training.run_container_job_impl(image="invalid/image")

    assert result["success"] is False
    assert "error" in result


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_fine_tune_without_peft(mock_client_cls: MagicMock) -> None:
    """fine_tune_impl works without PEFT config."""
    mock_client = mock_client_cls.return_value
    mock_client.train.return_value = "job-no-peft"

    result = training.fine_tune_impl(
        model="test/model",
        dataset="test/dataset",
        peft_method="none",
    )

    assert result["success"] is True
    assert result["job_id"] == "job-no-peft"


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_run_custom_training_failure(mock_client_cls: MagicMock) -> None:
    """run_custom_training_impl returns error when SDK raises."""
    mock_client = mock_client_cls.return_value
    mock_client.train.side_effect = RuntimeError("training failed")

    script_code = """
def train():
    pass
"""
    result = training.run_custom_training_impl(script_code=script_code)

    assert result["success"] is False
    assert "error" in result


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_run_custom_training_with_empty_func_args(mock_client_cls: MagicMock) -> None:
    """run_custom_training_impl handles empty func_args."""
    mock_client = mock_client_cls.return_value
    mock_client.train.return_value = "job-empty-args"

    script_code = """
def train():
    pass
"""
    result = training.run_custom_training_impl(
        script_code=script_code,
        func_args=None,
    )

    assert result["success"] is True
    assert result["job_id"] == "job-empty-args"


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_run_custom_training_invalid_script(mock_client_cls: MagicMock) -> None:
    """run_custom_training_impl returns error for invalid script_code."""
    result = training.run_custom_training_impl(script_code="invalid python syntax {")

    assert result["success"] is False
    assert "error" in result
    assert "syntax" in result["error"].lower()


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_run_custom_training_no_function(mock_client_cls: MagicMock) -> None:
    """run_custom_training_impl returns error when script_code has no function."""
    result = training.run_custom_training_impl(script_code="x = 1 + 2")

    assert result["success"] is False
    assert "error" in result
    assert "function" in result["error"].lower()

    assert result["success"] is True
    assert result["job_id"] == "job-container"
    assert result["image"].startswith("ghcr.io/myorg")

