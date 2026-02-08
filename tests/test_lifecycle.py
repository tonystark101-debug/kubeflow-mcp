"""Unit tests for lifecycle tools."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from kubeflow_mcp.tools import lifecycle


@patch("kubeflow_mcp.tools.lifecycle.TrainerClient")
def test_delete_job_success(mock_client_cls: MagicMock) -> None:
    """delete_job_impl returns success when SDK delete_job does not raise."""
    mock_client = mock_client_cls.return_value
    mock_client.delete_job.return_value = None

    result = lifecycle.delete_job_impl(job_id="job-1", namespace="ns")

    assert result["success"] is True
    assert result["job_id"] == "job-1"
    assert result["namespace"] == "ns"


@patch("kubeflow_mcp.tools.lifecycle.TrainerClient")
def test_delete_job_failure(mock_client_cls: MagicMock) -> None:
    """delete_job_impl returns error when SDK delete_job raises."""
    mock_client = mock_client_cls.return_value
    mock_client.delete_job.side_effect = RuntimeError("boom")

    result = lifecycle.delete_job_impl(job_id="job-1", namespace="ns")

    assert result["success"] is False
    assert "error" in result

