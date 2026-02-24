"""Discovery tools for cluster and training inspection.

These tools are read-only: they never modify the cluster. They provide
information about:

* Kubernetes cluster connectivity
* Available resources (GPUs, CPU, memory)
* Existing TrainJobs and ClusterTrainingRuntimes
* Raw YAML specs for runtimes and jobs
"""

from __future__ import annotations

from typing import Any, Dict, List

from kubernetes import client as k8s_client
from kubernetes import config as k8s_config
from mcp.server.fastmcp import FastMCP

from kubeflow.trainer import TrainerClient

from kubeflow_mcp.tools._client_utils import create_trainer_client


def _load_kube_config() -> None:
    """Load Kubernetes configuration if possible.

    This helper keeps the import and loading logic in one place to make
    mocking in tests straightforward.
    """
    # This will use KUBECONFIG or in-cluster config depending on environment.
    k8s_config.load_kube_config()


def get_cluster_info_impl() -> Dict[str, Any]:
    """Implementation for get_cluster_info MCP tool."""
    try:
        _load_kube_config()
        version_api = k8s_client.VersionApi()
        version = version_api.get_code()

        # We cannot easily get the API server URL from the config object here
        # without digging into internal state, so we only return the version.
        return {
            "connected": True,
            "kubernetes_version": getattr(version, "git_version", None),
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "connected": False,
            "error": str(exc),
        }


def get_cluster_resources_impl(namespace: str = "default") -> Dict[str, Any]:
    """Implementation for get_cluster_resources MCP tool."""
    try:
        _load_kube_config()
        core_api = k8s_client.CoreV1Api()
        nodes = core_api.list_node().items

        total_gpus = 0
        node_info: List[Dict[str, Any]] = []

        for node in nodes:
            capacity = getattr(node.status, "capacity", {}) or {}
            gpu_str = capacity.get("nvidia.com/gpu")
            gpu_count = int(gpu_str) if gpu_str is not None else 0
            total_gpus += gpu_count

            node_info.append(
                {
                    "name": getattr(node.metadata, "name", None),
                    "gpus": gpu_count,
                    "cpu": capacity.get("cpu"),
                    "memory": capacity.get("memory"),
                }
            )

        return {
            "namespace": namespace,
            "total_gpus": total_gpus,
            "nodes": node_info,
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "namespace": namespace,
            "error": str(exc),
        }


def list_training_jobs_impl(namespace: str = "default") -> Dict[str, Any]:
    """Implementation for list_training_jobs MCP tool."""
    client = create_trainer_client(namespace=namespace)
    try:
        jobs = client.list_jobs()
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "namespace": namespace,
            "error": str(exc),
        }

    result: List[Dict[str, Any]] = []
    for job in jobs:
        metadata = getattr(job, "metadata", None)
        status = getattr(job, "status", None)
        created = getattr(metadata, "creation_timestamp", None)

        result.append(
            {
                "name": getattr(metadata, "name", None),
                "phase": getattr(status, "phase", None),
                "creation_timestamp": created.isoformat() if created is not None else None,
            }
        )

    return {
        "namespace": namespace,
        "jobs": result,
        "count": len(result),
    }


def get_training_job_impl(job_id: str, namespace: str = "default") -> Dict[str, Any]:
    """Implementation for get_training_job MCP tool."""
    client = create_trainer_client(namespace=namespace)
    try:
        job = client.get_job(name=job_id)
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "job_id": job_id,
            "namespace": namespace,
            "error": str(exc),
        }

    metadata = getattr(job, "metadata", None)
    status = getattr(job, "status", None)
    spec = getattr(job, "spec", None)
    created = getattr(metadata, "creation_timestamp", None)

    return {
        "job_id": job_id,
        "namespace": namespace,
        "name": getattr(metadata, "name", None),
        "phase": getattr(status, "phase", None),
        "creation_timestamp": created.isoformat() if created is not None else None,
        "num_nodes": getattr(spec, "num_nodes", None),
        "resources_per_node": getattr(spec, "resources_per_node", None),
    }


def list_training_runtimes_impl() -> Dict[str, Any]:
    """Implementation for list_training_runtimes MCP tool."""
    client = TrainerClient()  # Runtimes are cluster-scoped, no namespace needed
    try:
        runtimes = client.list_runtimes()
    except Exception as exc:  # pragma: no cover - defensive
        return {"error": str(exc)}

    items: List[Dict[str, Any]] = []
    for rt in runtimes:
        metadata = getattr(rt, "metadata", None)
        spec = getattr(rt, "spec", None)
        items.append(
            {
                "name": getattr(metadata, "name", None),
                "type": getattr(spec, "type", None),
            }
        )

    return {
        "runtimes": items,
        "count": len(items),
    }


def get_runtime_spec_impl(name: str, namespace: str = "kubeflow") -> Dict[str, Any]:
    """Implementation for get_runtime_spec MCP tool.

    Fetches the raw ClusterTrainingRuntime object from Kubernetes and returns a
    simplified dictionary representation.
    """
    try:
        _load_kube_config()
        crd_api = k8s_client.CustomObjectsApi()
        # Group/version/kind follow the Trainer CRD; these may need adjustment
        obj = crd_api.get_namespaced_custom_object(
            group="training.kubeflow.org",
            version="v1",
            namespace=namespace,
            plural="clustertrainingruntimes",
            name=name,
        )
        return {"namespace": namespace, "name": name, "spec": obj}
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "namespace": namespace,
            "name": name,
            "error": str(exc),
        }


def get_job_spec_impl(job_id: str, namespace: str = "default") -> Dict[str, Any]:
    """Implementation for get_job_spec MCP tool.

    Fetches the raw TrainJob CR from Kubernetes and returns a simplified
    dictionary representation.
    """
    try:
        _load_kube_config()
        crd_api = k8s_client.CustomObjectsApi()
        obj = crd_api.get_namespaced_custom_object(
            group="training.kubeflow.org",
            version="v1",
            namespace=namespace,
            plural="trainjobs",
            name=job_id,
        )
        return {"namespace": namespace, "job_id": job_id, "spec": obj}
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "namespace": namespace,
            "job_id": job_id,
            "error": str(exc),
        }


def register_tools(server: FastMCP) -> None:
    """Register all discovery tools with the MCP server."""

    @server.tool()
    def get_cluster_info() -> Dict[str, Any]:
        """Get Kubernetes cluster connection information."""
        return get_cluster_info_impl()

    @server.tool()
    def get_cluster_resources(namespace: str = "default") -> Dict[str, Any]:
        """Get available cluster resources (GPUs, nodes, memory)."""
        return get_cluster_resources_impl(namespace=namespace)

    @server.tool()
    def list_training_jobs(namespace: str = "default") -> Dict[str, Any]:
        """List all training jobs in the specified namespace."""
        return list_training_jobs_impl(namespace=namespace)

    @server.tool()
    def get_training_job(job_id: str, namespace: str = "default") -> Dict[str, Any]:
        """Get detailed information about a specific training job."""
        return get_training_job_impl(job_id=job_id, namespace=namespace)

    @server.tool()
    def list_training_runtimes() -> Dict[str, Any]:
        """List available ClusterTrainingRuntimes."""
        return list_training_runtimes_impl()

    @server.tool()
    def get_runtime_spec(name: str, namespace: str = "kubeflow") -> Dict[str, Any]:
        """Get the raw ClusterTrainingRuntime spec as a dictionary."""
        return get_runtime_spec_impl(name=name, namespace=namespace)

    @server.tool()
    def get_job_spec(job_id: str, namespace: str = "default") -> Dict[str, Any]:
        """Get the raw TrainJob spec as a dictionary."""
        return get_job_spec_impl(job_id=job_id, namespace=namespace)


__all__ = [
    "register_tools",
    "get_cluster_info_impl",
    "get_cluster_resources_impl",
    "list_training_jobs_impl",
    "get_training_job_impl",
    "list_training_runtimes_impl",
    "get_runtime_spec_impl",
    "get_job_spec_impl",
]

