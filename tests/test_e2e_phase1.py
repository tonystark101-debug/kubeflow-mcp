"""End-to-end tests for Phase 1 minimal workflow.

Tests the complete fine-tune workflow:
1. get_cluster_resources() - Check GPU availability
2. estimate_resources() - Estimate memory needs
3. fine_tune() - Submit training job
4. get_training_job() - Check job status
5. get_training_logs() - View logs
6. wait_for_completion() - Wait for completion

All tests use mocks to avoid requiring a real cluster.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from kubeflow_mcp.tools import discovery, monitoring, planning, training


class MockTrainJob:
    """Mock TrainJob object for testing."""

    def __init__(self, name: str, status: str = "Running"):
        self.name = name
        self.status = status
        self.metadata = MagicMock()
        self.metadata.name = name
        self.metadata.creation_timestamp = MagicMock()
        self.metadata.creation_timestamp.isoformat = lambda: "2024-01-01T00:00:00"
        self.spec = MagicMock()
        self.spec.num_nodes = 1
        self.spec.resources_per_node = {"nvidia.com/gpu": 1}


class MockRuntime:
    """Mock Runtime object for testing."""

    def __init__(self, name: str, runtime_type: str = "torch-distributed"):
        self.name = name
        self.type = runtime_type
        self.metadata = MagicMock()
        self.metadata.name = name
        self.spec = MagicMock()
        self.spec.type = runtime_type


@patch("kubeflow_mcp.tools.discovery._load_kube_config")
@patch("kubernetes.client.CoreV1Api")
def test_get_cluster_resources_success(mock_api_cls, mock_load_config):
    """Test get_cluster_resources returns GPU information."""
    # Mock node with GPUs
    mock_node = MagicMock()
    mock_node.status.capacity = {"nvidia.com/gpu": "2", "cpu": "8", "memory": "32Gi"}
    mock_node.metadata.name = "node-1"

    mock_api = mock_api_cls.return_value
    mock_api.list_node.return_value.items = [mock_node]

    result = discovery.get_cluster_resources_impl(namespace="test-ns")

    assert result["namespace"] == "test-ns"
    assert result["total_gpus"] == 2
    assert len(result["nodes"]) == 1
    assert result["nodes"][0]["name"] == "node-1"
    assert result["nodes"][0]["gpus"] == 2


def test_estimate_resources_lora():
    """Test estimate_resources with LoRA."""
    result = planning.estimate_resources_impl(
        model="Qwen/Qwen2.5-7B",
        peft_method="lora",
        num_nodes=1,
        batch_size=4,
    )

    assert result["model"] == "Qwen/Qwen2.5-7B"
    assert result["peft_method"] == "lora"
    assert result["num_nodes"] == 1
    assert "gpu_memory_gb" in result
    assert result["gpu_memory_gb"] > 0
    assert result["recommended_gpus_per_node"] >= 1
    assert result["feasible"] is True
    assert result["estimation_method"] == "heuristic"


def test_estimate_resources_unknown_model():
    """Test estimate_resources with unknown model (should use default)."""
    result = planning.estimate_resources_impl(
        model="unknown/model-7b",
        peft_method="lora",
    )

    assert result["model"] == "unknown/model-7b"
    assert result["gpu_memory_gb"] > 0
    assert result["feasible"] is True


@patch("kubeflow_mcp.tools.monitoring.create_trainer_client")
@patch("kubeflow_mcp.tools.discovery.create_trainer_client")
@patch("kubeflow_mcp.tools.training.create_trainer_client")
def test_fine_tune_workflow_end_to_end(
    mock_training_client: MagicMock,
    mock_discovery_client: MagicMock,
    mock_monitoring_client: MagicMock,
) -> None:
    """Test complete fine-tune workflow end-to-end."""
    # Setup mocks
    mock_client = MagicMock()
    mock_training_client.return_value = mock_client
    mock_discovery_client.return_value = mock_client
    mock_monitoring_client.return_value = mock_client

    # Step 1: Check cluster resources
    with patch("kubeflow_mcp.tools.discovery._load_kube_config"), patch(
        "kubernetes.client.CoreV1Api"
    ) as mock_api_cls:
        mock_node = MagicMock()
        mock_node.status.capacity = {"nvidia.com/gpu": "4"}
        mock_node.metadata.name = "node-1"
        mock_api = mock_api_cls.return_value
        mock_api.list_node.return_value.items = [mock_node]

        resources = discovery.get_cluster_resources_impl(namespace="test-ns")
        assert resources["total_gpus"] == 4

    # Step 2: Estimate resources
    estimate = planning.estimate_resources_impl(
        model="Qwen/Qwen2.5-7B",
        peft_method="lora",
    )
    assert estimate["feasible"] is True

    # Step 3: Submit fine-tune job
    mock_client.train.return_value = "ft-qwen-test-123"

    job_result = training.fine_tune_impl(
        model="Qwen/Qwen2.5-7B",
        dataset="tatsu-lab/alpaca",
        peft_method="lora",
        namespace="test-ns",
    )

    assert job_result["success"] is True
    assert job_result["job_id"] == "ft-qwen-test-123"
    mock_client.train.assert_called_once()

    # Step 4: Get job status
    mock_job = MockTrainJob("ft-qwen-test-123", status="Running")
    mock_client.get_job.return_value = mock_job

    job_status = discovery.get_training_job_impl(
        job_id="ft-qwen-test-123",
        namespace="test-ns",
    )

    assert job_status["job_id"] == "ft-qwen-test-123"
    assert job_status["name"] == "ft-qwen-test-123"

    # Step 5: Get logs
    mock_client.get_job_logs.return_value = iter(["Epoch 1/3", "Loss: 0.5", "Epoch 2/3"])

    logs = monitoring.get_training_logs_impl(
        job_id="ft-qwen-test-123",
        namespace="test-ns",
    )

    assert logs["job_id"] == "ft-qwen-test-123"
    assert len(logs["logs"]) == 3
    assert "Epoch 1/3" in logs["logs"]

    # Step 6: Wait for completion
    completed_job = MockTrainJob("ft-qwen-test-123", status="Complete")
    mock_client.wait_for_job_status.return_value = completed_job

    wait_result = monitoring.wait_for_completion_impl(
        job_id="ft-qwen-test-123",
        namespace="test-ns",
        timeout_seconds=3600,
    )

    assert wait_result["completed"] is True
    assert wait_result["job_id"] == "ft-qwen-test-123"


@patch("kubeflow_mcp.tools.training.create_trainer_client")
def test_fine_tune_error_handling(mock_create_client):
    """Test error handling in fine_tune workflow."""
    mock_client = MagicMock()
    mock_create_client.return_value = mock_client
    mock_client.train.side_effect = RuntimeError("Insufficient GPUs")

    result = training.fine_tune_impl(
        model="Qwen/Qwen2.5-7B",
        dataset="tatsu-lab/alpaca",
        namespace="test-ns",
    )

    assert result["success"] is False
    assert "error" in result
    assert "Insufficient GPUs" in result["error"]


@patch("kubeflow_mcp.tools.discovery.create_trainer_client")
def test_get_training_job_not_found(mock_create_client):
    """Test get_training_job handles missing job."""
    mock_client = MagicMock()
    mock_create_client.return_value = mock_client
    mock_client.get_job.side_effect = ValueError("Job not found")

    result = discovery.get_training_job_impl(
        job_id="nonexistent-job",
        namespace="test-ns",
    )

    assert "error" in result
    assert result["job_id"] == "nonexistent-job"


@patch("kubeflow_mcp.tools.monitoring.create_trainer_client")
def test_get_training_logs_empty(mock_create_client):
    """Test get_training_logs handles empty logs."""
    mock_client = MagicMock()
    mock_create_client.return_value = mock_client
    mock_client.get_job_logs.return_value = iter([])

    result = monitoring.get_training_logs_impl(
        job_id="test-job",
        namespace="test-ns",
    )

    assert result["job_id"] == "test-job"
    assert result["logs"] == []


def test_estimate_resources_different_peft_methods():
    """Test estimate_resources with different PEFT methods."""
    models = ["Qwen/Qwen2.5-7B"]
    peft_methods = ["lora", "qlora", "none", "full"]

    for model in models:
        for peft_method in peft_methods:
            result = planning.estimate_resources_impl(
                model=model,
                peft_method=peft_method,
            )

            assert result["peft_method"] == peft_method
            assert result["gpu_memory_gb"] > 0

            # QLoRA should use less memory than LoRA
            if peft_method == "qlora":
                qlora_memory = result["gpu_memory_gb"]
            elif peft_method == "lora":
                lora_memory = result["gpu_memory_gb"]

    # QLoRA should use less memory than LoRA
    assert qlora_memory < lora_memory


@patch("kubeflow_mcp.tools.discovery.create_trainer_client")
def test_list_training_jobs(mock_create_client):
    """Test list_training_jobs returns job list."""
    mock_client = MagicMock()
    mock_create_client.return_value = mock_client

    mock_jobs = [
        MockTrainJob("job-1", status="Running"),
        MockTrainJob("job-2", status="Complete"),
    ]
    mock_client.list_jobs.return_value = mock_jobs

    result = discovery.list_training_jobs_impl(namespace="test-ns")

    assert result["namespace"] == "test-ns"
    assert result["count"] == 2
    assert len(result["jobs"]) == 2
    assert result["jobs"][0]["name"] == "job-1"
    assert result["jobs"][1]["name"] == "job-2"
