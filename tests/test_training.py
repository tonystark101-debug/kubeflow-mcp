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
    """run_custom_training_impl forwards module path and function name."""
    mock_client = mock_client_cls.return_value
    mock_client.train.return_value = "job-custom"

    result = training.run_custom_training_impl(
        module_path="my_project.training",
        func_name="train_fn",
        func_args={"learning_rate": 0.01},
        num_nodes=2,
        gpus_per_node=2,
        namespace="ns",
    )

    assert result["success"] is True
    assert result["job_id"] == "job-custom"
    assert result["module_path"] == "my_project.training"
    assert result["func_name"] == "train_fn"


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_run_container_job_success(mock_client_cls: MagicMock) -> None:
    """run_container_job_impl submits image and returns job_id."""
    mock_client = mock_client_cls.return_value
    mock_client.train.return_value = "job-container"

    result = training.run_container_job_impl(
        image="ghcr.io/myorg/trainer:v1",
        num_nodes=1,
        gpus_per_node=4,
        namespace="ns",
    )

    assert result["success"] is True
    assert result["job_id"] == "job-container"
    assert result["image"].startswith("ghcr.io/myorg")

