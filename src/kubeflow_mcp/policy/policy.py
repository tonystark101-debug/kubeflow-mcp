"""Policy enforcement for tool access control and namespace restrictions."""

from __future__ import annotations

from typing import Any, Dict, List, Set
import fnmatch


class Policy:
    """Policy enforcement for MCP tools.

    Supports:
    - Persona-based tool filtering
    - Category-based allow/deny patterns
    - Namespace restrictions
    - Risk-based filtering (destructive operations)
    """

    def __init__(
        self,
        allowed_tools: List[str] | None = None,
        denied_tools: List[str] | None = None,
        allowed_categories: List[str] | None = None,
        denied_categories: List[str] | None = None,
        allowed_namespaces: List[str] | None = None,
        read_only: bool = False,
    ):
        """Initialize policy.

        Args:
            allowed_tools: List of tool names to allow (glob patterns supported)
            denied_tools: List of tool names to deny (overrides allowed)
            allowed_categories: List of categories to allow (e.g., 'discovery', 'training')
            denied_categories: List of categories to deny
            allowed_namespaces: List of namespaces user can access
            read_only: If True, blocks all write/destructive operations
        """
        self.allowed_tools = set(allowed_tools or [])
        self.denied_tools = set(denied_tools or [])
        self.allowed_categories = set(allowed_categories or [])
        self.denied_categories = set(denied_categories or [])
        self.allowed_namespaces = set(allowed_namespaces or []) if allowed_namespaces else None
        self.read_only = read_only

        # Tool to category mapping (Phase 3 minimal - basic mapping)
        self._tool_categories: Dict[str, str] = {
            # Discovery
            "get_cluster_resources": "discovery",
            "list_training_jobs": "discovery",
            "get_training_job": "discovery",
            "list_runtimes": "discovery",
            "get_runtime": "discovery",
            # Planning
            "estimate_resources": "planning",
            "check_prerequisites": "planning",
            # Training
            "fine_tune": "training",
            "run_custom_training": "training",
            "run_container_training": "training",
            # Monitoring
            "get_training_logs": "monitoring",
            "get_training_events": "monitoring",
            "wait_for_training": "monitoring",
            # Lifecycle
            "delete_training_job": "lifecycle",
            "suspend_training_job": "lifecycle",
            "resume_training_job": "lifecycle",
        }

        # Tools that are destructive (for read_only mode)
        self._destructive_tools: Set[str] = {
            "fine_tune",
            "run_custom_training",
            "run_container_training",
            "delete_training_job",
            "suspend_training_job",
            "resume_training_job",
        }

    def is_tool_allowed(self, tool_name: str) -> bool:
        """Check if a tool is allowed by this policy.

        Args:
            tool_name: Name of the tool to check

        Returns:
            True if tool is allowed, False otherwise
        """
        # Read-only mode blocks all destructive tools
        if self.read_only and tool_name in self._destructive_tools:
            return False

        # Check explicit deny list (highest priority)
        for denied_pattern in self.denied_tools:
            if fnmatch.fnmatch(tool_name, denied_pattern):
                return False

        # Check category deny
        tool_category = self._tool_categories.get(tool_name)
        if tool_category and tool_category in self.denied_categories:
            return False

        # If no allow list specified, allow all (except denied)
        if not self.allowed_tools and not self.allowed_categories:
            return True

        # Check explicit allow list
        for allowed_pattern in self.allowed_tools:
            if fnmatch.fnmatch(tool_name, allowed_pattern):
                return True

        # Check category allow
        if tool_category and tool_category in self.allowed_categories:
            return True

        # Default deny if allow lists exist but tool doesn't match
        return False

    def is_namespace_allowed(self, namespace: str) -> bool:
        """Check if a namespace is allowed.

        Args:
            namespace: Namespace to check

        Returns:
            True if namespace is allowed, False otherwise
        """
        # If no namespace restrictions, allow all
        if self.allowed_namespaces is None:
            return True

        return namespace in self.allowed_namespaces

    def filter_tools(self, tool_names: List[str]) -> List[str]:
        """Filter a list of tools based on policy.

        Args:
            tool_names: List of tool names to filter

        Returns:
            Filtered list of allowed tool names
        """
        return [name for name in tool_names if self.is_tool_allowed(name)]


def load_policy(config: Dict[str, Any] | None = None) -> Policy:
    """Load policy from configuration dictionary.

    Args:
        config: Policy configuration dict (from YAML or dict)

    Returns:
        Policy instance
    """
    if not config:
        # Default: allow all (no restrictions)
        return Policy()

    policy_config = config.get("policy", {})
    allow = policy_config.get("allow", [])
    deny = policy_config.get("deny", [])

    # Parse allow/deny patterns
    allowed_tools = []
    allowed_categories = []
    denied_tools = []
    denied_categories = []

    for pattern in allow:
        if pattern.startswith("category:"):
            allowed_categories.append(pattern.replace("category:", ""))
        elif pattern.startswith("risk:"):
            # Risk-based filtering (e.g., risk:destructive)
            if "destructive" in pattern:
                # This would block destructive tools, but we handle via read_only
                pass
        else:
            allowed_tools.append(pattern)

    for pattern in deny:
        if pattern.startswith("category:"):
            denied_categories.append(pattern.replace("category:", ""))
        elif pattern.startswith("risk:"):
            if "destructive" in pattern:
                # Add destructive tools to deny list
                denied_tools.extend(["fine_tune", "run_custom_training", "run_container_training",
                                    "delete_training_job", "suspend_training_job", "resume_training_job"])
        else:
            denied_tools.append(pattern)

    return Policy(
        allowed_tools=allowed_tools if allowed_tools else None,
        denied_tools=denied_tools if denied_tools else None,
        allowed_categories=allowed_categories if allowed_categories else None,
        denied_categories=denied_categories if denied_categories else None,
        allowed_namespaces=policy_config.get("namespaces"),
        read_only=policy_config.get("read_only", False),
    )
