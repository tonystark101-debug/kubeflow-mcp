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


@patch("kubeflow_mcp.tools.monitoring.TrainerClient")
def test_get_training_logs_failure(mock_client_cls: MagicMock) -> None:
    """get_training_logs_impl returns error when SDK raises."""
    mock_client = mock_client_cls.return_value
    mock_client.get_job_logs.side_effect = RuntimeError("job not found")

    result = monitoring.get_training_logs_impl(job_id="missing", namespace="ns")

    assert "error" in result
    assert result["job_id"] == "missing"


@patch("kubeflow_mcp.tools.monitoring.TrainerClient")
def test_get_training_logs_list_format(mock_client_cls: MagicMock) -> None:
    """get_training_logs_impl handles list format logs."""
    mock_client = mock_client_cls.return_value
    mock_client.get_job_logs.return_value = ["line1", "line2", "line3"]

    result = monitoring.get_training_logs_impl(job_id="job-1", namespace="ns")

    assert result["logs"] == ["line1", "line2", "line3"]


@patch("kubeflow_mcp.tools.monitoring.k8s_config.load_kube_config")
@patch("kubeflow_mcp.tools.monitoring.k8s_client.CoreV1Api")
def test_get_job_events_empty(
    mock_core_api: MagicMock, mock_load: MagicMock
) -> None:
    """get_job_events_impl handles no events."""
    mock_core_api.return_value.list_namespaced_event.return_value.items = []

    result = monitoring.get_job_events_impl(job_id="job-1", namespace="ns")

    assert result["count"] == 0
    assert result["events"] == []


@patch("kubeflow_mcp.tools.monitoring.k8s_config.load_kube_config")
@patch("kubeflow_mcp.tools.monitoring.k8s_client.CoreV1Api")
def test_get_job_events_api_error(
    mock_core_api: MagicMock, mock_load: MagicMock
) -> None:
    """get_job_events_impl returns error when API fails."""
    mock_core_api.return_value.list_namespaced_event.side_effect = RuntimeError("API error")

    result = monitoring.get_job_events_impl(job_id="job-1", namespace="ns")

    assert "error" in result
    assert result["job_id"] == "job-1"


@patch("kubeflow_mcp.tools.monitoring.TrainerClient")
def test_wait_for_completion_timeout(mock_client_cls: MagicMock) -> None:
    """wait_for_completion_impl handles timeout."""
    mock_client = mock_client_cls.return_value
    mock_client.wait_for_job_status.side_effect = TimeoutError("timeout")

    result = monitoring.wait_for_completion_impl(
        job_id="job-1",
        namespace="ns",
        timeout_seconds=1,
    )

    assert result["completed"] is False
    assert "error" in result


@patch("kubeflow_mcp.tools.monitoring.TrainerClient")
def test_wait_for_completion_status_missing_phase(mock_client_cls: MagicMock) -> None:
    """wait_for_completion_impl handles status without phase attribute."""
    status = SimpleNamespace(status="Succeeded")  # No phase, has status
    mock_client = mock_client_cls.return_value
    mock_client.wait_for_job_status.return_value = status

    result = monitoring.wait_for_completion_impl(job_id="job-1", namespace="ns")

    assert result["completed"] is True
    assert result["status"] == "Succeeded"
