"""Basic integration tests for Phase 1.

These tests verify that the MCP tools work together correctly in end-to-end
workflows, even though we're still using mocks. This validates the tool
registration and calling flow across all tool categories.

Note: Full integration tests with real TrainerClient and Kubernetes cluster
will come when we add E2E testing infrastructure.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict

from unittest.mock import MagicMock, patch

import pytest

from kubeflow_mcp import server
from kubeflow_mcp.tools import discovery, lifecycle, monitoring, training


@patch("kubeflow_mcp.tools.discovery.k8s_config.load_kube_config")
@patch("kubeflow_mcp.tools.discovery.k8s_client.VersionApi")
@patch("kubeflow_mcp.tools.discovery.k8s_client.CoreV1Api")
def test_discovery_workflow(
    mock_core_api: MagicMock,
    mock_version_api: MagicMock,
    mock_load: MagicMock,
) -> None:
    """Test discovery workflow: check cluster, then check resources."""
    # Setup: Mock cluster info
    version_obj = SimpleNamespace(git_version="v1.28.0")
    mock_version_api.return_value.get_code.return_value = version_obj
    
    # Setup: Mock cluster resources
    node = SimpleNamespace(
        metadata=SimpleNamespace(name="gpu-node"),
        status=SimpleNamespace(
            capacity={"nvidia.com/gpu": "8", "cpu": "32", "memory": "128Gi"}
        ),
    )
    mock_core_api.return_value.list_node.return_value.items = [node]
    
    # Step 1: Check cluster connectivity
    cluster_info = discovery.get_cluster_info_impl()
    assert cluster_info["connected"] is True
    assert cluster_info["kubernetes_version"] == "v1.28.0"
    
    # Step 2: Check available resources
    resources = discovery.get_cluster_resources_impl(namespace="ml-team")
    assert resources["namespace"] == "ml-team"
    assert resources["total_gpus"] == 8
    assert len(resources["nodes"]) == 1


@patch("kubeflow_mcp.tools.training.TrainerClient")
def test_training_workflow(mock_client_class: MagicMock) -> None:
    """Test training workflow: fine-tune, then check job status."""
    mock_client = MagicMock()
    mock_client_class.return_value = mock_client
    mock_client.train.return_value = "ft-qwen-alpaca-abc123"
    
    # Step 1: Submit fine-tuning job
    result = training.fine_tune_impl(
        model="Qwen/Qwen2.5-7B-Instruct",
        dataset="tatsu-lab/alpaca",
        peft_method="lora",
        epochs=3,
    )
    
    assert result["success"] is True
    assert result["job_id"] == "ft-qwen-alpaca-abc123"
    assert mock_client.train.called
    
    # Step 2: Check job status (mocked)
    mock_job = SimpleNamespace(
        metadata=SimpleNamespace(name="ft-qwen-alpaca-abc123"),
        status=SimpleNamespace(phase="Running"),
        spec=SimpleNamespace(num_nodes=1, resources_per_node={"nvidia.com/gpu": 1}),
    )
    mock_client.get_job.return_value = mock_job
    
    job_info = discovery.get_training_job_impl("ft-qwen-alpaca-abc123")
    assert job_info["job_id"] == "ft-qwen-alpaca-abc123"
    assert job_info["phase"] == "Running"


@patch("kubeflow_mcp.tools.training.TrainerClient")
@patch("kubeflow_mcp.tools.monitoring.TrainerClient")
def test_full_workflow_discovery_to_monitoring(
    mock_monitoring_client: MagicMock,
    mock_training_client: MagicMock,
) -> None:
    """Test full workflow: discovery → training → monitoring."""
    # Setup training client
    mock_train_client = MagicMock()
    mock_training_client.return_value = mock_train_client
    mock_train_client.train.return_value = "job-xyz"
    
    # Setup monitoring client
    mock_mon_client = MagicMock()
    mock_monitoring_client.return_value = mock_mon_client
    mock_mon_client.get_job_logs.return_value = "Epoch 1/3\nLoss: 0.5\n"
    
    # Step 1: Check resources
    with patch("kubeflow_mcp.tools.discovery.k8s_config.load_kube_config"), \
         patch("kubeflow_mcp.tools.discovery.k8s_client.CoreV1Api") as mock_api:
        node = SimpleNamespace(
            metadata=SimpleNamespace(name="node-1"),
            status=SimpleNamespace(capacity={"nvidia.com/gpu": "4"}),
        )
        mock_api.return_value.list_node.return_value.items = [node]
        
        resources = discovery.get_cluster_resources_impl()
        assert resources["total_gpus"] == 4
    
    # Step 2: Submit job
    job_result = training.fine_tune_impl(
        model="test/model",
        dataset="test/dataset",
    )
    assert job_result["success"] is True
    job_id = job_result["job_id"]
    
    # Step 3: Get logs
    logs = monitoring.get_training_logs_impl(job_id)
    assert logs["job_id"] == job_id
    assert len(logs["logs"]) > 0


@patch("kubeflow_mcp.tools.discovery.k8s_config.load_kube_config")
def test_tools_handle_connection_failure_gracefully(mock_load: MagicMock) -> None:
    """Test that tools handle connection failures without crashing."""
    mock_load.side_effect = FileNotFoundError("kubeconfig not found")
    
    # Discovery tools should return error dicts, not raise exceptions
    cluster_info = discovery.get_cluster_info_impl()
    assert cluster_info["connected"] is False
    assert "error" in cluster_info
    
    resources = discovery.get_cluster_resources_impl()
    assert "error" in resources
    assert resources["namespace"] == "default"


@patch("kubeflow_mcp.tools.training.TrainerClient")
@patch("kubeflow_mcp.tools.lifecycle.TrainerClient")
def test_training_to_lifecycle_workflow(
    mock_lifecycle_client: MagicMock,
    mock_training_client: MagicMock,
) -> None:
    """Test workflow: train → delete."""
    # Setup training
    mock_train_client = MagicMock()
    mock_training_client.return_value = mock_train_client
    mock_train_client.train.return_value = "job-to-delete"
    
    # Submit job
    result = training.fine_tune_impl(model="test/model", dataset="test/dataset")
    job_id = result["job_id"]
    
    # Delete job
    mock_del_client = MagicMock()
    mock_lifecycle_client.return_value = mock_del_client
    
    delete_result = lifecycle.delete_job_impl(job_id)
    assert delete_result["success"] is True
    assert delete_result["job_id"] == job_id
    assert mock_del_client.delete_job.called


def test_server_can_be_imported() -> None:
    """Test that the server module can be imported and used."""
    from kubeflow_mcp import server
    from kubeflow_mcp.server import mcp, create_server
    
    assert server is not None
    assert mcp is not None
    assert create_server is not None
    
    # Should be able to create a new server instance
    new_server = create_server()
    assert new_server is not None
    assert isinstance(new_server, type(mcp))  # Same type


def test_all_tool_modules_can_be_imported() -> None:
    """Test that all tool modules can be imported."""
    from kubeflow_mcp.tools import discovery, lifecycle, monitoring, training
    
    assert discovery is not None
    assert training is not None
    assert monitoring is not None
    assert lifecycle is not None
    
    # Check key functions exist
    assert hasattr(discovery, "get_cluster_info_impl")
    assert hasattr(training, "fine_tune_impl")
    assert hasattr(monitoring, "get_training_logs_impl")
    assert hasattr(lifecycle, "delete_job_impl")
