"""Monitoring tools for Kubeflow Trainer jobs via MCP.

These tools expose:

* get_training_logs(job_id)  -> TrainerClient.get_job_logs()
* get_job_events(job_id)     -> Kubernetes events
* wait_for_completion(job_id)-> TrainerClient.wait_for_job_status()
"""

from __future__ import annotations

from typing import Any, Dict, List

from kubernetes import client as k8s_client
from kubernetes import config as k8s_config
from mcp.server.fastmcp import FastMCP

from kubeflow.trainer import TrainerClient
from kubeflow.trainer.constants import constants as trainer_constants

from kubeflow_mcp.tools._client_utils import create_trainer_client


def _load_kube_config() -> None:
    """Load Kubernetes configuration."""
    k8s_config.load_kube_config()


def get_training_logs_impl(
    job_id: str, namespace: str = "default", step: str = "node-0"
) -> Dict[str, Any]:
    """Implementation for get_training_logs MCP tool."""
    client = create_trainer_client(namespace=namespace)
    try:
        logs = client.get_job_logs(name=job_id, step=step, follow=False)
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "job_id": job_id,
            "namespace": namespace,
            "error": str(exc),
        }

    # Ensure we always return a list of strings
    if isinstance(logs, str):
        log_lines: List[str] = logs.splitlines()
    else:
        log_lines = list(logs)

    return {
        "job_id": job_id,
        "namespace": namespace,
        "logs": log_lines,
    }


def get_job_events_impl(job_id: str, namespace: str = "default") -> Dict[str, Any]:
    """Implementation for get_job_events MCP tool."""
    try:
        _load_kube_config()
        core_api = k8s_client.CoreV1Api()
        events = core_api.list_namespaced_event(namespace=namespace).items
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "job_id": job_id,
            "namespace": namespace,
            "error": str(exc),
        }

    related_events: List[Dict[str, Any]] = []
    for event in events:
        involved = getattr(event, "involved_object", None)
        if getattr(involved, "name", None) != job_id:
            continue

        ts = getattr(event, "last_timestamp", None) or getattr(
            event, "event_time", None
        )
        related_events.append(
            {
                "type": getattr(event, "type", None),
                "reason": getattr(event, "reason", None),
                "message": getattr(event, "message", None),
                "timestamp": ts.isoformat() if ts is not None else None,
            }
        )

    return {
        "job_id": job_id,
        "namespace": namespace,
        "events": related_events,
        "count": len(related_events),
    }


def wait_for_completion_impl(
    job_id: str,
    namespace: str = "default",
    timeout_seconds: int = 3600,
) -> Dict[str, Any]:
    """Implementation for wait_for_completion MCP tool."""
    client = create_trainer_client(namespace=namespace)
    # wait_for_job_status uses timeout (not timeout_seconds) and status set

    job = client.wait_for_job_status(
        name=job_id,
        status={trainer_constants.TRAINJOB_COMPLETE},
        timeout=timeout_seconds,
    )

    return {
        "job_id": job_id,
        "namespace": namespace,
        "completed": True,
        "status": getattr(job, "status", None),
    }


def register_tools(server: FastMCP) -> None:
    """Register all monitoring tools with the MCP server."""

    @server.tool()
    def get_training_logs(
        job_id: str, namespace: str = "default", step: str = "node-0"
    ) -> Dict[str, Any]:
        """Get logs for a specific training job.

        Args:
            job_id: Name of the training job
            namespace: Kubernetes namespace
            step: Step name (e.g., 'node-0', 'dataset-initializer'). Defaults to 'node-0'
        """
        return get_training_logs_impl(job_id=job_id, namespace=namespace, step=step)

    @server.tool()
    def get_job_events(job_id: str, namespace: str = "default") -> Dict[str, Any]:
        """Get Kubernetes events related to a specific training job."""
        return get_job_events_impl(job_id=job_id, namespace=namespace)

    @server.tool()
    def wait_for_completion(
        job_id: str,
        namespace: str = "default",
        timeout_seconds: int = 3600,
    ) -> Dict[str, Any]:
        """Wait for a training job to complete."""
        return wait_for_completion_impl(
            job_id=job_id,
            namespace=namespace,
            timeout_seconds=timeout_seconds,
        )


__all__ = [
    "register_tools",
    "get_training_logs_impl",
    "get_job_events_impl",
    "wait_for_completion_impl",
]

