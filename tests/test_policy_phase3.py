"""Tests for Phase 3 policy enforcement."""

import pytest

from kubeflow_mcp.policy.policy import Policy, load_policy


class TestPolicy:
    """Tests for Policy class."""

    def test_policy_allow_all_by_default(self):
        """Test that policy allows all tools by default."""
        policy = Policy()
        assert policy.is_tool_allowed("fine_tune") is True
        assert policy.is_tool_allowed("get_training_job") is True

    def test_policy_allow_specific_tools(self):
        """Test policy with specific allowed tools."""
        policy = Policy(allowed_tools=["get_training_job", "list_training_jobs"])
        assert policy.is_tool_allowed("get_training_job") is True
        assert policy.is_tool_allowed("fine_tune") is False

    def test_policy_deny_overrides_allow(self):
        """Test that deny list overrides allow list."""
        policy = Policy(
            allowed_tools=["fine_tune", "get_training_job"],
            denied_tools=["fine_tune"],
        )
        assert policy.is_tool_allowed("fine_tune") is False
        assert policy.is_tool_allowed("get_training_job") is True

    def test_policy_category_allow(self):
        """Test policy with category-based allow."""
        policy = Policy(allowed_categories=["discovery", "monitoring"])
        assert policy.is_tool_allowed("get_training_job") is True  # discovery
        assert policy.is_tool_allowed("get_training_logs") is True  # monitoring
        assert policy.is_tool_allowed("fine_tune") is False  # training

    def test_policy_category_deny(self):
        """Test policy with category-based deny."""
        policy = Policy(denied_categories=["training", "lifecycle"])
        assert policy.is_tool_allowed("fine_tune") is False  # training
        assert policy.is_tool_allowed("delete_training_job") is False  # lifecycle
        assert policy.is_tool_allowed("get_training_job") is True  # discovery

    def test_policy_read_only_mode(self):
        """Test read-only mode blocks destructive tools."""
        policy = Policy(read_only=True)
        assert policy.is_tool_allowed("fine_tune") is False
        assert policy.is_tool_allowed("run_custom_training") is False
        assert policy.is_tool_allowed("delete_training_job") is False
        assert policy.is_tool_allowed("get_training_job") is True  # read-only allowed

    def test_policy_namespace_restriction(self):
        """Test namespace restrictions."""
        policy = Policy(allowed_namespaces=["ml-team-dev", "ml-team-prod"])
        assert policy.is_namespace_allowed("ml-team-dev") is True
        assert policy.is_namespace_allowed("ml-team-prod") is True
        assert policy.is_namespace_allowed("default") is False

    def test_policy_no_namespace_restriction(self):
        """Test that no namespace restriction allows all."""
        policy = Policy()
        assert policy.is_namespace_allowed("any-namespace") is True

    def test_policy_filter_tools(self):
        """Test tool filtering."""
        policy = Policy(allowed_categories=["discovery", "monitoring"])
        tools = ["get_training_job", "fine_tune", "get_training_logs", "delete_training_job"]
        filtered = policy.filter_tools(tools)
        assert "get_training_job" in filtered
        assert "get_training_logs" in filtered
        assert "fine_tune" not in filtered
        assert "delete_training_job" not in filtered

    def test_load_policy_from_config(self):
        """Test loading policy from configuration dict."""
        config = {
            "policy": {
                "allow": ["category:discovery", "fine_tune"],
                "deny": ["delete_*"],
                "namespaces": ["ml-team-dev"],
                "read_only": False,
            }
        }
        policy = load_policy(config)
        assert policy.is_tool_allowed("get_training_job") is True  # discovery category
        assert policy.is_tool_allowed("fine_tune") is True  # explicitly allowed
        assert policy.is_tool_allowed("delete_training_job") is False  # denied pattern
        assert policy.is_namespace_allowed("ml-team-dev") is True

    def test_load_policy_read_only(self):
        """Test loading read-only policy."""
        config = {
            "policy": {
                "read_only": True,
            }
        }
        policy = load_policy(config)
        assert policy.read_only is True
        assert policy.is_tool_allowed("fine_tune") is False
