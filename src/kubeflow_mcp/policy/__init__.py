"""Policy enforcement for multi-tenancy and access control."""

from kubeflow_mcp.policy.policy import Policy, load_policy

__all__ = ["Policy", "load_policy"]
