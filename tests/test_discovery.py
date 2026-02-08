"""Unit tests for discovery tools."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

from unittest.mock import MagicMock, patch

import pytest

from kubeflow_mcp.tools import discovery


@patch("kubeflow_mcp.tools.discovery.k8s_config.load_kube_config")
@patch("kubeflow_mcp.tools.discovery.k8s_client.VersionApi")
def test_get_cluster_info_success(mock_version_api: MagicMock, mock_load: MagicMock) -> None:
    """get_cluster_info_impl returns connected=True on success."""
    version_obj = SimpleNamespace(git_version="v1.28.0")
    mock_version_api.return_value.get_code.return_value = version_obj

    result = discovery.get_cluster_info_impl()

    assert result["connected"] is True
    assert result["kubernetes_version"] == "v1.28.0"


@patch("kubeflow_mcp.tools.discovery.k8s_config.load_kube_config")
@patch("kubeflow_mcp.tools.discovery.k8s_client.VersionApi")
def test_get_cluster_info_failure(mock_version_api: MagicMock, mock_load: MagicMock) -> None:
    """get_cluster_info_impl returns connected=False on failure."""
    mock_version_api.return_value.get_code.side_effect = RuntimeError("boom")

    result = discovery.get_cluster_info_impl()

    assert result["connected"] is False
    assert "error" in result


@patch("kubeflow_mcp.tools.discovery.k8s_config.load_kube_config")
@patch("kubeflow_mcp.tools.discovery.k8s_client.CoreV1Api")
def test_get_cluster_resources_with_gpus(
    mock_core_api: MagicMock, mock_load: MagicMock
) -> None:
    """get_cluster_resources_impl aggregates GPU counts across nodes."""
    node = SimpleNamespace(
        metadata=SimpleNamespace(name="node-1"),
        status=SimpleNamespace(capacity={"nvidia.com/gpu": "4", "cpu": "16", "memory": "64Gi"}),
    )
    mock_core_api.return_value.list_node.return_value.items = [node]

    result = discovery.get_cluster_resources_impl(namespace="ml-team")

    assert result["namespace"] == "ml-team"
    assert result["total_gpus"] == 4
    assert len(result["nodes"]) == 1
    assert result["nodes"][0]["gpus"] == 4


@patch("kubeflow_mcp.tools.discovery.TrainerClient")
def test_list_training_jobs_success(mock_client_cls: MagicMock) -> None:
    """list_training_jobs_impl returns simplified job list."""
    job = SimpleNamespace(
        metadata=SimpleNamespace(name="job-1", creation_timestamp=None),
        status=SimpleNamespace(phase="Running"),
    )
    mock_client_cls.return_value.list_jobs.return_value = [job]

    result = discovery.list_training_jobs_impl(namespace="ns")

    assert result["namespace"] == "ns"
    assert result["count"] == 1
    assert result["jobs"][0]["name"] == "job-1"
    assert result["jobs"][0]["phase"] == "Running"


@patch("kubeflow_mcp.tools.discovery.TrainerClient")
def test_get_training_job_success(mock_client_cls: MagicMock) -> None:
    """get_training_job_impl returns job details."""
    job = SimpleNamespace(
        metadata=SimpleNamespace(name="job-1", creation_timestamp=None),
        status=SimpleNamespace(phase="Succeeded"),
        spec=SimpleNamespace(num_nodes=2, resources_per_node={"nvidia.com/gpu": 1}),
    )
    mock_client_cls.return_value.get_job.return_value = job

    result = discovery.get_training_job_impl(job_id="job-1", namespace="ns")

    assert result["job_id"] == "job-1"
    assert result["namespace"] == "ns"
    assert result["phase"] == "Succeeded"
    assert result["num_nodes"] == 2
    assert result["resources_per_node"]["nvidia.com/gpu"] == 1


@patch("kubeflow_mcp.tools.discovery.TrainerClient")
def test_list_training_runtimes_success(mock_client_cls: MagicMock) -> None:
    """list_training_runtimes_impl returns simplified runtime list."""
    rt = SimpleNamespace(
        metadata=SimpleNamespace(name="rt-1"),
        spec=SimpleNamespace(type="torch-distributed"),
    )
    mock_client_cls.return_value.list_runtimes.return_value = [rt]

    result = discovery.list_training_runtimes_impl()

    assert result["count"] == 1
    assert result["runtimes"][0]["name"] == "rt-1"
    assert result["runtimes"][0]["type"] == "torch-distributed"


@patch("kubeflow_mcp.tools.discovery.k8s_config.load_kube_config")
@patch("kubeflow_mcp.tools.discovery.k8s_client.CustomObjectsApi")
def test_get_runtime_spec_success(
    mock_co_api: MagicMock, mock_load: MagicMock
) -> None:
    """get_runtime_spec_impl returns raw spec object."""
    obj = {"kind": "ClusterTrainingRuntime", "metadata": {"name": "rt-1"}}
    mock_co_api.return_value.get_namespaced_custom_object.return_value = obj

    result = discovery.get_runtime_spec_impl(name="rt-1", namespace="kubeflow")

    assert result["name"] == "rt-1"
    assert result["namespace"] == "kubeflow"
    assert result["spec"]["kind"] == "ClusterTrainingRuntime"


@patch("kubeflow_mcp.tools.discovery.k8s_config.load_kube_config")
@patch("kubeflow_mcp.tools.discovery.k8s_client.CustomObjectsApi")
def test_get_job_spec_success(
    mock_co_api: MagicMock, mock_load: MagicMock
) -> None:
    """get_job_spec_impl returns raw TrainJob spec."""
    obj = {"kind": "TrainJob", "metadata": {"name": "job-1"}}
    mock_co_api.return_value.get_namespaced_custom_object.return_value = obj

    result = discovery.get_job_spec_impl(job_id="job-1", namespace="ns")

    assert result["job_id"] == "job-1"
    assert result["namespace"] == "ns"
    assert result["spec"]["kind"] == "TrainJob"

