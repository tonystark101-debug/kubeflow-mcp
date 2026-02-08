"""Kubeflow MCP Server package.

This package implements an MCP server that wraps the Kubeflow Trainer SDK
(`kubeflow.trainer.TrainerClient`) and exposes training operations as MCP tools.
"""

from .server import mcp

__all__ = ["mcp"]

