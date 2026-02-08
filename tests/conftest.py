"""Shared pytest fixtures for Kubeflow MCP tests."""

from __future__ import annotations

from typing import Generator

import pytest


@pytest.fixture(autouse=True)
def _no_kube_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent real kubeconfig loading during tests by default.

    Individual tests can override this fixture if they want to exercise the
    real Kubernetes client against a test cluster.
    """

    def _fake_load_kube_config(*args, **kwargs) -> None:  # pragma: no cover - trivial
        raise RuntimeError("kubeconfig loading disabled in tests")

    try:
        import kubernetes.config as k8s_config
    except ImportError:  # pragma: no cover - defensive
        return

    monkeypatch.setattr(k8s_config, "load_kube_config", _fake_load_kube_config, raising=False)


