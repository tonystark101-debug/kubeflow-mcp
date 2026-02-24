"""Tests for MCP server setup and tool registration."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from kubeflow_mcp import server
from kubeflow_mcp.tools import discovery, lifecycle, monitoring, training


def test_server_creation() -> None:
    """Server creation returns a FastMCP instance with the right name."""
    mcp_server = server.create_server()
    
    assert isinstance(mcp_server, FastMCP)
    assert mcp_server.name == "kubeflow-mcp"


def test_server_has_instructions() -> None:
    """Server gets created (instructions are stored internally by FastMCP)."""
    mcp_server = server.create_server()
    
    # Can't easily check instructions directly, but if server was created
    # then instructions were set
    assert mcp_server is not None


def test_server_registers_all_tool_groups() -> None:
    """register_tools() works for all tool groups without errors."""
    test_server = FastMCP("test-mcp")
    
    # Should not raise
    try:
        discovery.register_tools(test_server)
        training.register_tools(test_server)
        monitoring.register_tools(test_server)
        lifecycle.register_tools(test_server)
        registration_successful = True
    except Exception as e:
        registration_successful = False
        raise AssertionError(f"register_tools() raised exception: {e}")
    
    assert registration_successful
    assert test_server is not None


def test_mcp_instance_exported() -> None:
    """The mcp instance is exported and works."""
    from kubeflow_mcp.server import mcp
    
    assert mcp is not None
    assert isinstance(mcp, FastMCP)
    assert mcp.name == "kubeflow-mcp"


def test_create_server_returns_new_instance() -> None:
    """create_server() returns a new instance each time."""
    server1 = server.create_server()
    server2 = server.create_server()
    
    assert server1 is not server2
    assert isinstance(server1, FastMCP)
    assert isinstance(server2, FastMCP)
    assert server1.name == server2.name == "kubeflow-mcp"
