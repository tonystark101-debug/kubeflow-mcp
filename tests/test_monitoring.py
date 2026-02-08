"""Unit tests for monitoring tools."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from kubeflow_mcp.tools import monitoring


@patch("kubeflow_mcp.tools.monitoring.TrainerClient")
def test_get_training_logs_success(mock_client_cls: MagicMock) -> None:
    """get_training_logs_impl returns logs as list of strings."""
    mock_client = mock_client_cls.return_value
    mock_client.get_job_logs.return_value = "line1\nline2"

    result = monitoring.get_training_logs_impl(job_id="job-1", namespace="ns")

    assert result["job_id"] == "job-1"
    assert result["namespace"] == "ns"
    assert result["logs"] == ["line1", "line2"]


@patch("kubeflow_mcp.tools.monitoring.k8s_config.load_kube_config")
@patch("kubeflow_mcp.tools.monitoring.k8s_client.CoreV1Api")
def test_get_job_events_filters_by_job_id(
    mock_core_api: MagicMock, mock_load: MagicMock
) -> None:
    """get_job_events_impl returns only events for the given job."""
    ev1 = SimpleNamespace(
        involved_object=SimpleNamespace(name="job-1"),
        type="Normal",
        reason="Started",
        message="Started pod",
        last_timestamp=None,
        event_time=None,
    )
    ev2 = SimpleNamespace(
        involved_object=SimpleNamespace(name="other"),
        type="Normal",
        reason="Unrelated",
        message="Ignored",
        last_timestamp=None,
        event_time=None,
    )
    mock_core_api.return_value.list_namespaced_event.return_value.items = [ev1, ev2]

    result = monitoring.get_job_events_impl(job_id="job-1", namespace="ns")

    assert result["job_id"] == "job-1"
    assert result["namespace"] == "ns"
    assert result["count"] == 1
    assert result["events"][0]["reason"] == "Started"


@patch("kubeflow_mcp.tools.monitoring.TrainerClient")
def test_wait_for_completion_success(mock_client_cls: MagicMock) -> None:
    """wait_for_completion_impl returns completed=True and status."""
    status = SimpleNamespace(phase="Succeeded")
    mock_client = mock_client_cls.return_value
    mock_client.wait_for_job_status.return_value = status

    result = monitoring.wait_for_completion_impl(
        job_id="job-1",
        namespace="ns",
        timeout_seconds=10,
    )

    assert result["job_id"] == "job-1"
    assert result["namespace"] == "ns"
    assert result["completed"] is True
    assert result["status"] == "Succeeded"

