"""Tests for Phase 2 planning tools: check_prerequisites."""

import pytest
from unittest.mock import MagicMock, patch

from kubeflow_mcp.tools.planning import check_prerequisites_impl


class TestCheckPrerequisites:
    """Tests for check_prerequisites tool."""

    @patch("kubeflow_mcp.tools.discovery.get_cluster_resources_impl")
    @patch("kubeflow_mcp.tools._client_utils.create_trainer_client")
    def test_check_prerequisites_success(self, mock_create_client, mock_get_resources):
        """Test successful prerequisite check."""
        # Mock cluster resources
        mock_get_resources.return_value = {
            "connected": True,
            "total_gpus": 8,
            "available_gpus": 4,
        }

        # Mock runtime check
        mock_client = MagicMock()
        mock_runtime = MagicMock()
        mock_runtime.name = "torch-distributed"
        mock_client.list_runtimes.return_value = [mock_runtime]
        mock_create_client.return_value = mock_client

        result = check_prerequisites_impl(
            gpus_required=2,
            gpu_memory_gb=24.0,
            namespace="default",
            runtime="torch-distributed",
        )

        assert result["all_checks_passed"] is True
        assert result["cluster_connected"] is True
        assert result["gpu_available"] is True
        assert result["runtime_available"] is True
        assert result["details"]["gpu"]["required"] == 2
        assert result["details"]["gpu"]["available"] == 4

    @patch("kubeflow_mcp.tools.discovery.get_cluster_resources_impl")
    def test_check_prerequisites_insufficient_gpus(self, mock_get_resources):
        """Test prerequisite check with insufficient GPUs."""
        mock_get_resources.return_value = {
            "connected": True,
            "total_gpus": 4,
            "available_gpus": 1,
        }

        result = check_prerequisites_impl(
            gpus_required=4,
            namespace="default",
        )

        assert result["all_checks_passed"] is False
        assert result["gpu_available"] is False
        assert result["details"]["gpu"]["sufficient"] is False

    @patch("kubeflow_mcp.tools.discovery.get_cluster_resources_impl")
    @patch("kubeflow_mcp.tools._client_utils.create_trainer_client")
    def test_check_prerequisites_runtime_not_found(self, mock_create_client, mock_get_resources):
        """Test prerequisite check with runtime not found."""
        mock_get_resources.return_value = {
            "connected": True,
            "total_gpus": 8,
            "available_gpus": 4,
        }

        mock_client = MagicMock()
        mock_runtime = MagicMock()
        mock_runtime.name = "torch-distributed"
        mock_client.list_runtimes.return_value = [mock_runtime]
        mock_create_client.return_value = mock_client

        result = check_prerequisites_impl(
            gpus_required=2,
            namespace="default",
            runtime="nonexistent-runtime",
        )

        assert result["all_checks_passed"] is False
        assert result["runtime_available"] is False
        assert "nonexistent-runtime" in result["details"]["runtime"]["requested"]

    @patch("kubeflow_mcp.tools.discovery.get_cluster_resources_impl")
    def test_check_prerequisites_cluster_not_connected(self, mock_get_resources):
        """Test prerequisite check when cluster is not connected."""
        mock_get_resources.return_value = {
            "connected": False,
        }

        result = check_prerequisites_impl(
            gpus_required=1,
            namespace="default",
        )

        assert result["all_checks_passed"] is False
        assert result["cluster_connected"] is False

    @patch("kubeflow_mcp.tools.discovery.get_cluster_resources_impl")
    def test_check_prerequisites_no_runtime_check(self, mock_get_resources):
        """Test prerequisite check without runtime validation."""
        mock_get_resources.return_value = {
            "connected": True,
            "total_gpus": 8,
            "available_gpus": 4,
        }

        result = check_prerequisites_impl(
            gpus_required=2,
            namespace="default",
            runtime=None,
        )

        assert result["runtime_available"] is True  # Default to True if not checking
        assert result["details"]["runtime"]["check_skipped"] is True

    @patch("kubeflow_mcp.tools.discovery.get_cluster_resources_impl")
    @patch("kubeflow_mcp.tools._client_utils.create_trainer_client")
    def test_check_prerequisites_runtime_error(self, mock_create_client, mock_get_resources):
        """Test prerequisite check when runtime check fails."""
        mock_get_resources.return_value = {
            "connected": True,
            "total_gpus": 8,
            "available_gpus": 4,
        }

        # Mock runtime check error
        mock_create_client.side_effect = Exception("Connection failed")

        result = check_prerequisites_impl(
            gpus_required=2,
            namespace="default",
            runtime="torch-distributed",
        )

        assert result["all_checks_passed"] is False
        assert result["runtime_available"] is False
        assert "error" in result["details"]["runtime"]

    @patch("kubeflow_mcp.tools.discovery.get_cluster_resources_impl")
    def test_check_prerequisites_exception_handling(self, mock_get_resources):
        """Test prerequisite check exception handling."""
        mock_get_resources.side_effect = Exception("Unexpected error")

        result = check_prerequisites_impl(
            gpus_required=1,
            namespace="default",
        )

        assert result["all_checks_passed"] is False
        assert "error" in result["details"]

    @patch("kubeflow_mcp.tools.discovery.get_cluster_resources_impl")
    @patch("kubeflow_mcp.tools._client_utils.create_trainer_client")
    def test_check_prerequisites_multiple_runtimes(self, mock_create_client, mock_get_resources):
        """Test prerequisite check with multiple available runtimes."""
        mock_get_resources.return_value = {
            "connected": True,
            "total_gpus": 8,
            "available_gpus": 4,
        }

        mock_client = MagicMock()
        mock_runtime1 = MagicMock()
        mock_runtime1.name = "torch-distributed"
        mock_runtime2 = MagicMock()
        mock_runtime2.name = "tensorflow-distributed"
        mock_client.list_runtimes.return_value = [mock_runtime1, mock_runtime2]
        mock_create_client.return_value = mock_client

        result = check_prerequisites_impl(
            gpus_required=2,
            namespace="default",
            runtime="tensorflow-distributed",
        )

        assert result["all_checks_passed"] is True
        assert result["runtime_available"] is True
        assert "tensorflow-distributed" in result["details"]["runtime"]["available_runtimes"]
