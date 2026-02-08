# Kubeflow MCP Server (Phase 1 - TrainerClient)

This project implements **Phase 1** of KEP-936: a Model Context Protocol (MCP) Server
that wraps the **Kubeflow Trainer SDK** (`kubeflow.trainer.TrainerClient`) and exposes
training operations to AI agents (Claude, Cursor, etc.) via tools.

The MCP server:

- **Does not** re-implement training logic
- **Does** import and wrap existing SDK types:
  `TrainerClient`, `BuiltinTrainer`, `CustomTrainer`, `CustomTrainerContainer`, etc.
- Provides:
  - Discovery tools (cluster + TrainJob info)
  - Training tools (fine-tune, custom training, container jobs)
  - Monitoring tools (logs, status, events)
  - Lifecycle tools (delete jobs)

> Core Principle: MCP wraps the SDK and adds a natural language interface.

## Project Layout

```text
kubeflow-mcp/
├── pyproject.toml              # Package config + dependencies
├── README.md                   # This file
├── src/kubeflow_mcp/
│   ├── __init__.py
│   ├── server.py               # FastMCP server entrypoint
│   └── tools/
│       ├── __init__.py
│       ├── discovery.py        # 7 discovery tools
│       ├── training.py         # 3 training tools
│       ├── monitoring.py       # 3 monitoring tools
│       └── lifecycle.py        # 1 lifecycle tool
└── tests/
    ├── conftest.py
    ├── test_discovery.py
    ├── test_training.py
    ├── test_monitoring.py
    └── test_lifecycle.py
```

## Dependencies

- Python 3.9+
- `kubeflow` SDK `>=0.3.0`
- `mcp` `>=1.0.0`
- `kubernetes` Python client `>=28.0.0`

Install for development:

```bash
cd kubeflow-mcp
pip install -e ".[dev]"
```

## MCP Server

The main MCP server is defined in `src/kubeflow_mcp/server.py` and uses
`FastMCP` from the `mcp` package. It registers all tools from `kubeflow_mcp.tools`.

MCP clients (Claude Desktop, Cursor, etc.) can load this server and call tools like:

- `get_cluster_info`
- `get_cluster_resources`
- `list_training_jobs`
- `fine_tune`
- `run_custom_training`
- `run_container_job`
- `get_training_logs`
- `delete_job`

## Running Tests

From the `kubeflow-mcp` directory:

```bash
pytest -q
```

Tests use `pytest` and `unittest.mock` to:

- Mock the Kubeflow SDK (`TrainerClient`, trainers, etc.)
- Mock the Kubernetes Python client
- Verify that each tool:
  - Calls the correct SDK or K8s APIs
  - Handles success and failure cleanly
  - Returns simple JSON-serializable dictionaries

## Status

Phase 1 focuses on:

- ✅ FastMCP server with discovery tools
- ✅ `fine_tune` wrapping `BuiltinTrainer` (TorchTune)
- ✅ `run_custom_training` wrapping `CustomTrainer`
- ✅ `run_container_job` wrapping `CustomTrainerContainer`
- ✅ Basic monitoring tools (logs, status, events)
- ✅ Lifecycle tool (`delete_job`)

Future phases (not in this repo yet) will cover:

- Pre-flight validation (resource estimation, prerequisites)
- Policy-based access control
- Progress tracking with metrics
- OptimizerClient (Katib) integration

