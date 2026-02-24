"""FastMCP server entrypoint for Kubeflow Trainer MCP.

This server exposes a set of MCP tools that wrap the Kubeflow Trainer SDK
(`kubeflow.trainer.TrainerClient`) so AI agents can:

* Discover cluster and training information
* Submit fine-tuning, custom, and container-based training jobs
* Monitor logs, status, and events
* Delete completed or failed jobs
"""

from mcp.server.fastmcp import FastMCP

from kubeflow_mcp.tools import discovery, lifecycle, monitoring, planning, training


MCP_NAME = "kubeflow-mcp"

MCP_INSTRUCTIONS = """
Kubeflow MCP Server - AI Model Training on Kubernetes

WORKFLOW: Fine-Tuning (BuiltinTrainer)
1. get_cluster_resources() → Check GPU availability
2. estimate_resources(model, peft_method) → Estimate memory needs
3. fine_tune(model, dataset, ...) → Submit training job
4. get_training_job(job_id) → Inspect job status
5. get_training_logs(job_id) → View training logs

WORKFLOW: Custom Training (CustomTrainer)
1. get_cluster_resources() → Check GPU availability
2. run_custom_training(module_path, func_name, func_args, ...) → Submit job
3. get_training_logs(job_id) → View output

WORKFLOW: Container Training (CustomTrainerContainer)
1. get_cluster_resources() → Check GPU availability
2. run_container_job(image, ...) → Submit job
3. get_training_logs(job_id) → View output

All tools are read-only unless they explicitly create or delete jobs.
"""


def create_server() -> FastMCP:
    """Create and configure the FastMCP server instance."""
    server = FastMCP(MCP_NAME, instructions=MCP_INSTRUCTIONS)

    # Register all tool groups
    discovery.register_tools(server)
    planning.register_tools(server)
    training.register_tools(server)
    monitoring.register_tools(server)
    lifecycle.register_tools(server)

    return server


# Exported server instance for MCP clients
mcp = create_server()

__all__ = ["mcp", "create_server"]

