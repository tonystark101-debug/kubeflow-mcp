"""Lifecycle tools for managing Kubeflow Trainer jobs via MCP."""

from __future__ import annotations

from typing import Any, Dict

from mcp.server.fastmcp import FastMCP

from kubeflow.trainer import TrainerClient


def delete_job_impl(job_id: str, namespace: str = "default") -> Dict[str, Any]:
    """Implementation for delete_job MCP tool."""
    client = TrainerClient()
    try:
        client.delete_job(name=job_id, namespace=namespace)
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "success": False,
            "job_id": job_id,
            "namespace": namespace,
            "error": str(exc),
        }

    return {
        "success": True,
        "job_id": job_id,
        "namespace": namespace,
    }


def register_tools(server: FastMCP) -> None:
    """Register lifecycle tools with the MCP server."""

    @server.tool()
    def delete_job(job_id: str, namespace: str = "default") -> Dict[str, Any]:
        """Delete a training job."""
        return delete_job_impl(job_id=job_id, namespace=namespace)


__all__ = ["register_tools", "delete_job_impl"]

