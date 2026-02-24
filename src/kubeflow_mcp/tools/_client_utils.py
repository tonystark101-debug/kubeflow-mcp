"""Utility functions for creating TrainerClient with proper namespace configuration."""

from __future__ import annotations

from typing import Optional

from kubeflow.common.types import KubernetesBackendConfig
from kubeflow.trainer import TrainerClient


def create_trainer_client(namespace: Optional[str] = None) -> TrainerClient:
    """Create a TrainerClient with optional namespace configuration.

    Args:
        namespace: Kubernetes namespace. If None, uses default from kubeconfig.

    Returns:
        TrainerClient instance configured for the specified namespace.
    """
    if namespace:
        backend_config = KubernetesBackendConfig(namespace=namespace)
        return TrainerClient(backend_config=backend_config)
    return TrainerClient()
