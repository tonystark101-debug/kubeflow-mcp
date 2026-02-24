"""Training tools for submitting Kubeflow Trainer jobs via MCP.

These tools wrap the Kubeflow Trainer SDK:

* BuiltinTrainer  -> fine_tune()
* CustomTrainer   -> run_custom_training()
* CustomTrainerContainer -> run_container_job()

All tools construct SDK objects and call TrainerClient.train().
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from mcp.server.fastmcp import FastMCP

from kubeflow.trainer import (
    BuiltinTrainer,
    CustomTrainer,
    CustomTrainerContainer,
    HuggingFaceDatasetInitializer,
    HuggingFaceModelInitializer,
    Initializer,
    LoraConfig,
    TorchTuneConfig,
    TrainerClient,
)
from kubeflow.trainer.options import Name

from kubeflow_mcp.tools._client_utils import create_trainer_client


def fine_tune_impl(
    model: str,
    dataset: str,
    peft_method: str = "lora",
    epochs: int = 3,
    batch_size: int = 4,
    num_nodes: int = 1,
    gpus_per_node: int = 1,
    namespace: str = "default",
) -> Dict[str, Any]:
    """Implementation for fine_tune MCP tool.

    This follows the example in KEP-936: it uses BuiltinTrainer + TorchTuneConfig
    and HuggingFace initializers.
    """
    client = create_trainer_client(namespace=namespace)

    peft_config = None
    if peft_method == "lora":
        peft_config = LoraConfig(lora_rank=16, lora_alpha=32)

    trainer = BuiltinTrainer(
        config=TorchTuneConfig(
            epochs=epochs,
            batch_size=batch_size,
            num_nodes=num_nodes,
            resources_per_node={"nvidia.com/gpu": gpus_per_node},
            peft_config=peft_config,
        )
    )

    initializer = Initializer(
        model=HuggingFaceModelInitializer(storage_uri=f"hf://{model}"),
        dataset=HuggingFaceDatasetInitializer(storage_uri=f"hf://{dataset}"),
    )

    try:
        job_name = client.train(
            trainer=trainer,
            initializer=initializer,
            options=[Name(f"ft-{model.split('/')[-1]}-{dataset.split('/')[-1]}")],
        )
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "success": False,
            "error": str(exc),
            "model": model,
            "dataset": dataset,
            "namespace": namespace,
        }

    return {
        "success": True,
        "job_id": job_name,
        "model": model,
        "dataset": dataset,
        "namespace": namespace,
    }


def _script_code_to_callable(script_code: str) -> Callable:
    """Convert Python source code string to a Callable function.

    This follows the mentor's guidance: accept script_code: str, use importlib
    to create a Callable, then pass to SDK's CustomTrainer.

    Args:
        script_code: Python source code as a string. Must define a function.

    Returns:
        A callable function object.

    Raises:
        ValueError: If script_code doesn't define a function or compilation fails.
    """
    # Compile the script code
    try:
        code_obj = compile(script_code, "<string>", "exec")
    except SyntaxError as e:
        raise ValueError(f"Invalid Python syntax in script_code: {e}") from e

    # Execute in a new namespace to capture the function
    namespace: Dict[str, Any] = {}
    exec(code_obj, namespace)

    # Find the first callable that's not a builtin
    func = None
    for name, obj in namespace.items():
        if callable(obj) and not isinstance(obj, type) and not name.startswith("__"):
            func = obj
            break

    if func is None:
        raise ValueError(
            "script_code must define at least one function. No callable found."
        )

    return func


def run_custom_training_impl(
    script_code: str,
    func_args: Dict[str, Any] | None = None,
    num_nodes: int = 1,
    gpus_per_node: int = 1,
    namespace: str = "default",
) -> Dict[str, Any]:
    """Implementation for run_custom_training MCP tool.

    Accepts Python source code as a string, converts it to a Callable using
    importlib/compile pattern, then passes to SDK's CustomTrainer.

    This aligns with MCP best practices (stateless, schema-first) and keeps
    code visible to LLMs.
    """
    func_args = func_args or {}
    client = create_trainer_client(namespace=namespace)

    try:
        # Convert script_code string to Callable
        train_func = _script_code_to_callable(script_code)
    except ValueError as e:
        return {
            "success": False,
            "error": str(e),
            "namespace": namespace,
        }

    # Pass Callable to CustomTrainer (SDK expects Callable, not string)
    trainer = CustomTrainer(
        func=train_func,
        func_args=func_args,
        num_nodes=num_nodes,
        resources_per_node={"nvidia.com/gpu": gpus_per_node},
    )

    try:
        job_name = client.train(trainer=trainer)
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "success": False,
            "error": str(exc),
            "namespace": namespace,
        }

    return {
        "success": True,
        "job_id": job_name,
        "namespace": namespace,
    }


def run_container_job_impl(
    image: str,
    num_nodes: int = 1,
    gpus_per_node: int = 1,
    namespace: str = "default",
) -> Dict[str, Any]:
    """Implementation for run_container_job MCP tool.

    This uses CustomTrainerContainer with the provided image and resource
    configuration.
    """
    client = create_trainer_client(namespace=namespace)

    trainer = CustomTrainerContainer(
        image=image,
        num_nodes=num_nodes,
        resources_per_node={"nvidia.com/gpu": gpus_per_node},
    )

    try:
        job_name = client.train(trainer=trainer)
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "success": False,
            "error": str(exc),
            "image": image,
            "namespace": namespace,
        }

    return {
        "success": True,
        "job_id": job_name,
        "image": image,
        "namespace": namespace,
    }


def register_tools(server: FastMCP) -> None:
    """Register all training tools with the MCP server."""

    @server.tool()
    def fine_tune(
        model: str,
        dataset: str,
        peft_method: str = "lora",
        epochs: int = 3,
        batch_size: int = 4,
        num_nodes: int = 1,
        gpus_per_node: int = 1,
        namespace: str = "default",
    ) -> Dict[str, Any]:
        """Fine-tune a model using BuiltinTrainer with TorchTune."""
        return fine_tune_impl(
            model=model,
            dataset=dataset,
            peft_method=peft_method,
            epochs=epochs,
            batch_size=batch_size,
            num_nodes=num_nodes,
            gpus_per_node=gpus_per_node,
            namespace=namespace,
        )

    @server.tool()
    def run_custom_training(
        script_code: str,
        func_args: Dict[str, Any] | None = None,
        num_nodes: int = 1,
        gpus_per_node: int = 1,
        namespace: str = "default",
    ) -> Dict[str, Any]:
        """Run a custom training function using CustomTrainer.

        Accepts Python source code as a string. The code should define a
        training function that will be executed on the cluster.

        Example:
            script_code: \"def train(learning_rate): ...\"
        """
        return run_custom_training_impl(
            script_code=script_code,
            func_args=func_args,
            num_nodes=num_nodes,
            gpus_per_node=gpus_per_node,
            namespace=namespace,
        )

    @server.tool()
    def run_container_job(
        image: str,
        num_nodes: int = 1,
        gpus_per_node: int = 1,
        namespace: str = "default",
    ) -> Dict[str, Any]:
        """Run a pre-built training container using CustomTrainerContainer."""
        return run_container_job_impl(
            image=image,
            num_nodes=num_nodes,
            gpus_per_node=gpus_per_node,
            namespace=namespace,
        )


__all__ = [
    "register_tools",
    "fine_tune_impl",
    "run_custom_training_impl",
    "run_container_job_impl",
]

