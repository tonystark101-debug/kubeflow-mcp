# Project 6 – Phase 1 Code Explanation (Layman Friendly)

This document explains **all the code we just wrote** for Phase 1 of the
Kubeflow MCP Server, in simple terms.

---

## 1. Big Picture

- We created a **small Python package** called `kubeflow-mcp`.
- It contains a **server** that speaks the **Model Context Protocol (MCP)**.
- The server exposes a set of **tools** that:
  - Read information about your cluster and training jobs
  - Start new training jobs
  - Watch logs and status
  - Delete jobs
- Internally, those tools **just call the Kubeflow Trainer SDK** (`TrainerClient`).

Think of it as:

> Claude / Cursor → MCP tools → our wrapper functions → Kubeflow TrainerClient → Kubernetes

We **never re-implement training logic**; we just **wire parameters into the SDK**.

---

## 2. `pyproject.toml` – Project Config

File: `kubeflow-mcp/pyproject.toml`

This tells Python how to treat this as a package.

- **Name**: `kubeflow-mcp`
- **Python version**: 3.9+
- **Dependencies**:
  - `kubeflow>=0.3.0` – Kubeflow SDK
  - `mcp>=1.0.0` – Model Context Protocol implementation (FastMCP)
  - `kubernetes>=28.0.0` – K8s Python client
- **Dev dependencies**:
  - `pytest`, `pytest-cov`, `pytest-mock`, `ruff` for tests + linting

This is what lets someone do:

```bash
cd kubeflow-mcp
pip install -e ".[dev]"
```

and get everything they need.

---

## 3. `README.md` – Human Overview

File: `kubeflow-mcp/README.md`

This explains:

- What the project is (MCP server wrapping Kubeflow Trainer)
- Directory structure
- How to install dev deps
- How to run tests
- What Phase 1 includes / excludes

This is what mentors and other contributors see first.

---

## 4. `src/kubeflow_mcp/__init__.py`

File: `kubeflow-mcp/src/kubeflow_mcp/__init__.py`

Very small file:

- Imports `mcp` from `server.py`
- Exports it via `__all__ = ["mcp"]`

This means **MCP clients can just import `kubeflow_mcp` and get the server**.

---

## 5. `server.py` – FastMCP Server

File: `kubeflow-mcp/src/kubeflow_mcp/server.py`

This is the **entrypoint for MCP**.

### Key parts:

```python
from mcp.server.fastmcp import FastMCP
from kubeflow_mcp.tools import discovery, lifecycle, monitoring, training

MCP_NAME = "kubeflow-mcp"

MCP_INSTRUCTIONS = \"\"\"
... explanation for AI agents ...
\"\"\"
```

- We import `FastMCP` (library that knows MCP protocol).
- We import our **tool modules** (discovery, training, monitoring, lifecycle).
- We define a name and a **long instructions string** which tells the AI:
  - What this server does
  - Typical workflows (fine-tuning, custom training, container training)

### Creating the server:

```python
def create_server() -> FastMCP:
    server = FastMCP(MCP_NAME, instructions=MCP_INSTRUCTIONS)

    # Register all tool groups
    discovery.register_tools(server)
    training.register_tools(server)
    monitoring.register_tools(server)
    lifecycle.register_tools(server)

    return server

mcp = create_server()
```

- `create_server()` builds a FastMCP server and **registers all tools**.
- `mcp` is the actual server instance used by MCP clients.

This file does **not** start any network server by itself – the MCP runtime (Claude, Cursor) handles that.

---

## 6. `tools/__init__.py`

File: `kubeflow-mcp/src/kubeflow_mcp/tools/__init__.py`

Just declares what submodules exist (discovery, training, monitoring, lifecycle). Helpful for imports and clarity.

---

## 7. `tools/discovery.py` – Read-Only Info

File: `kubeflow-mcp/src/kubeflow_mcp/tools/discovery.py`

These functions **never change the cluster**. They **only read** information.

### Helper: `_load_kube_config()`

```python
def _load_kube_config() -> None:
    k8s_config.load_kube_config()
```

- Loads Kubernetes config from `~/.kube/config` (or in-cluster).
- Centralized so we can easily mock it in tests.

### Tool impls vs MCP wrappers

We use a pattern:

- `xyz_impl(...)` – real logic (easy to unit test)
- `register_tools(server)` – MCP entrypoints calling the `*_impl` functions

Example:

```python
def get_cluster_info_impl() -> Dict[str, Any]:
    try:
        _load_kube_config()
        version_api = k8s_client.VersionApi()
        version = version_api.get_code()
        return {"connected": True, "kubernetes_version": version.git_version}
    except Exception as exc:
        return {"connected": False, "error": str(exc)}

def register_tools(server: FastMCP) -> None:
    @server.tool()
    def get_cluster_info() -> Dict[str, Any]:
        return get_cluster_info_impl()
```

You test `get_cluster_info_impl` directly, and MCP only calls that.

### Discovery functions (Phase 1)

1. **`get_cluster_info_impl()`**
   - Loads kubeconfig
   - Calls Kubernetes `VersionApi`
   - Returns `connected: True/False` and `kubernetes_version` or `error`

2. **`get_cluster_resources_impl(namespace)`**
   - Lists nodes via `CoreV1Api`
   - For each node, checks `status.capacity` for `"nvidia.com/gpu"`
   - Sums GPUs, returns per-node CPU/memory
   - Output: `{namespace, total_gpus, nodes: [...]}`

3. **`list_training_jobs_impl(namespace)`**
   - Calls `TrainerClient().list_jobs(namespace=...)`
   - For each job, extracts:
     - `metadata.name`
     - `status.phase`
     - `creation_timestamp`
   - Returns `{namespace, jobs: [...], count}`

4. **`get_training_job_impl(job_id, namespace)`**
   - Calls `TrainerClient().get_job(name=job_id, namespace=...)`
   - Extracts:
     - `name`
     - `phase`
     - `num_nodes`
     - `resources_per_node`
   - Returns everything in a simple dict

5. **`list_training_runtimes_impl()`**
   - Calls `TrainerClient().list_runtimes()`
   - For each runtime, extracts `metadata.name` and `spec.type`
   - Returns `{runtimes: [...], count}`

6. **`get_runtime_spec_impl(name, namespace="kubeflow")`**
   - Uses `CustomObjectsApi().get_namespaced_custom_object` for:
     - group: `training.kubeflow.org`
     - version: `v1`
     - plural: `clustertrainingruntimes`
   - Returns raw object as `spec`

7. **`get_job_spec_impl(job_id, namespace="default")`**
   - Same idea, but for:
     - plural: `trainjobs`
   - Returns `{namespace, job_id, spec}`

These match the **Discovery Tools** section of the KEP.

---

## 8. `tools/training.py` – Submit Jobs

File: `kubeflow-mcp/src/kubeflow_mcp/tools/training.py`

These functions **start new training jobs**.

We import from `kubeflow.trainer`:

- `TrainerClient`
- `BuiltinTrainer`
- `CustomTrainer`
- `CustomTrainerContainer`
- `TorchTuneConfig`
- `LoraConfig`
- `HuggingFaceModelInitializer`, `HuggingFaceDatasetInitializer`
- `Initializer`
- `Name` (for job naming)

### 1. `fine_tune_impl(...)`

Purpose: **zero-code fine-tuning** like the KEP example.

Steps:

1. Create `LoraConfig` if `peft_method == "lora"`.
2. Create `TorchTuneConfig` with epochs, batch size, num_nodes, GPU resources, `peft_config`.
3. Wrap it into `BuiltinTrainer(config=...)`.
4. Create `Initializer` with:
   - `HuggingFaceModelInitializer(storage_uri=f"hf://{model}")`
   - `HuggingFaceDatasetInitializer(storage_uri=f"hf://{dataset}")`
5. Call:
   ```python
   job_name = client.train(
       trainer=trainer,
       initializer=initializer,
       options=[Name(f"ft-{model-last-part}-{dataset-last-part}")],
   )
   ```
6. On success → return `{success: True, job_id, model, dataset, namespace}`
7. On exception → `{success: False, error: "...", ...}`

The MCP wrapper `fine_tune(...)` just calls `fine_tune_impl(...)`.

### 2. `run_custom_training_impl(...)`

Purpose: run a **user-defined training function**.

Security note: the KEP example used raw `script_code + exec`. We chose a **safer** approach:

- Expect a **module path** and function name that can be resolved in the training container.
- Example: `module_path="my_project.training"`, `func_name="train_fn"`.
- We pass that through to `CustomTrainer` as a string like `"my_project.training:train_fn"`.

Steps:

1. Build `CustomTrainer`:
   ```python
   trainer = CustomTrainer(
       func=f"{module_path}:{func_name}",
       func_args=func_args or {},
       num_nodes=num_nodes,
       resources_per_node={"nvidia.com/gpu": gpus_per_node},
   )
   ```
2. Call `TrainerClient().train(trainer=trainer)`.
3. On success → `{success: True, job_id, module_path, func_name, namespace}`
4. On error → `{success: False, error, ...}`

The exact way `CustomTrainer` resolves the function is handled in the SDK / container image.

### 3. `run_container_job_impl(...)`

Purpose: run a **pre-built training container**.

Steps:

1. Build `CustomTrainerContainer(image=image, num_nodes=..., resources_per_node={...})`.
2. Call `TrainerClient().train(trainer=trainer)`.
3. Return `{success, job_id, image, namespace}` or error.

Again, MCP wrappers just call these `*_impl` functions.

---

## 9. `tools/monitoring.py` – Logs & Status

File: `kubeflow-mcp/src/kubeflow_mcp/tools/monitoring.py`

We provide **basic monitoring**:

- Logs
- Events
- Wait for completion

### Helper: `_load_kube_config()`

Same idea as in discovery – centralized K8s config load for mocking.

### 1. `get_training_logs_impl(job_id, namespace)`

Steps:

1. Call `TrainerClient().get_job_logs(name=job_id, namespace=namespace)`.
2. If logs is a string, split into lines.
3. Return `{job_id, namespace, logs: [lines...]}`.

### 2. `get_job_events_impl(job_id, namespace)`

Steps:

1. Load kubeconfig and get `CoreV1Api`.
2. Call `list_namespaced_event(namespace)`.
3. Filter events where `involved_object.name == job_id`.
4. For each event, pick `type`, `reason`, `message`, `timestamp`.
5. Return `{job_id, namespace, events: [...], count}`.

### 3. `wait_for_completion_impl(job_id, namespace, timeout_seconds)`

Steps:

1. Call `TrainerClient().wait_for_job_status(name=job_id, namespace=namespace, timeout_seconds=...)`.
2. Extract status phase (e.g. `Succeeded`, `Failed`).
3. Return `{job_id, namespace, completed: True/False, status}`.

If anything fails (timeout, exception), we set `completed=False` and return `error`.

---

## 10. `tools/lifecycle.py` – Delete Jobs

File: `kubeflow-mcp/src/kubeflow_mcp/tools/lifecycle.py`

One simple tool:

### `delete_job_impl(job_id, namespace)`

Steps:

1. Call `TrainerClient().delete_job(name=job_id, namespace=namespace)`.
2. On success → `{success: True, job_id, namespace}`.
3. On exception → `{success: False, error, job_id, namespace}`.

MCP wrapper `delete_job(...)` just calls this impl.

---

## 11. Tests – What We Verify

Folder: `kubeflow-mcp/tests/`

We wrote **unit tests** for each tool group using `pytest` and `unittest.mock`.

### `conftest.py`

- Auto-fixture that **disables real kubeconfig loading** in tests:
  - If anything tries to hit a real cluster, it fails fast.

### `test_discovery.py`

We test:

- `get_cluster_info_impl()` – success and failure path.
- `get_cluster_resources_impl()` – GPU counts and node data.
- `list_training_jobs_impl()` – correct structure from mocked jobs.
- `get_training_job_impl()` – status and spec fields returned.
- `list_training_runtimes_impl()` – runtime name/type.
- `get_runtime_spec_impl()` – raw CRD object returned.
- `get_job_spec_impl()` – raw TrainJob CRD object returned.

All K8s and SDK calls are **mocked** – no real cluster needed.

### `test_training.py`

We test:

- `fine_tune_impl()` – returns success + job_id when `TrainerClient.train` works.
- `fine_tune_impl()` – returns error when `TrainerClient.train` raises.
- `run_custom_training_impl()` – forwards `module_path` + `func_name` and returns job_id.
- `run_container_job_impl()` – forwards image, returns job_id.

Again, `TrainerClient` is mocked.

### `test_monitoring.py`

We test:

- `get_training_logs_impl()` – string logs → `[\"line1\", \"line2\"]`.
- `get_job_events_impl()` – filters events by `job_id` only.
- `wait_for_completion_impl()` – marks `completed=True` and copies `status.phase`.

### `test_lifecycle.py`

We test:

- `delete_job_impl()` – success path and error path.

---

## 12. How This Matches Phase 1 of KEP-936

From the KEP:

- ✅ FastMCP server with discovery tools
- ✅ `fine_tune()` wrapping `BuiltinTrainer` (TorchTune)
- ✅ `run_custom_training()` wrapping `CustomTrainer`
- ✅ `run_container_job()` wrapping `CustomTrainerContainer`
- ✅ Basic monitoring tools (logs, status, events)
- ✅ Lifecycle (`delete_job`)
- ✅ Uses `kubeflow.trainer.TrainerClient` and related types

Tools we deliberately **did not** implement yet (future phases):

- `estimate_resources`, `check_prerequisites`, `validate_config` (Phase 2)
- Policy enforcement (Phase 3)
- `suspend_job`, `resume_job` (Phase 4)
- `get_training_progress` with metrics (Phase 5)

---

## 13. Mental Model Summary

In the simplest terms:

- We built a **thin adapter** between:
  - **MCP tools** (what Claude/Cursor call)
  - **Kubeflow Trainer SDK** (what actually runs jobs)

- Each tool:
  1. Takes simple JSON-like arguments (strings/ints/dicts)
  2. Builds the right **Kubeflow SDK objects**
  3. Calls `TrainerClient` methods
  4. Returns a **simple Python dict** that MCP can turn into JSON

- Tests prove that:
  - We call the right SDK/K8s APIs
  - We handle success and error paths
  - We never need a real cluster to validate logic

This is exactly what mentors want to see for Phase 1: **no magic, no reimplementation, just a clean, well-tested wrapper around the existing SDK.**

