"""Training tools for submitting Kubeflow Trainer jobs via MCP.

These tools wrap the Kubeflow Trainer SDK:

* BuiltinTrainer  -> fine_tune()
* CustomTrainer   -> run_custom_training()
* CustomTrainerContainer -> run_container_job()

All tools construct SDK objects and call TrainerClient.train().
"""

from __future__ import annotations

from typing import Any, Dict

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
    client = TrainerClient()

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


def run_custom_training_impl(
    module_path: str,
    func_name: str,
    func_args: Dict[str, Any] | None = None,
    num_nodes: int = 1,
    gpus_per_node: int = 1,
    namespace: str = "default",
) -> Dict[str, Any]:
    """Implementation for run_custom_training MCP tool.

    For security reasons we avoid executing arbitrary script code. Instead we
    expect a Python module path and function name that are importable in the
    training image. The MCP layer simply forwards this configuration to the
    Kubeflow Trainer SDK.
    """
    func_args = func_args or {}
    client = TrainerClient()

    # The CustomTrainer will resolve the function inside the container image
    # based on module_path and func_name. The exact behavior depends on the
    # Trainer implementation; here we only pass through configuration.
    trainer = CustomTrainer(
        func=f"{module_path}:{func_name}",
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
            "module_path": module_path,
            "func_name": func_name,
            "namespace": namespace,
        }

    return {
        "success": True,
        "job_id": job_name,
        "module_path": module_path,
        "func_name": func_name,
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
    client = TrainerClient()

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
        module_path: str,
        func_name: str,
        func_args: Dict[str, Any] | None = None,
        num_nodes: int = 1,
        gpus_per_node: int = 1,
        namespace: str = "default",
    ) -> Dict[str, Any]:
        """Run a custom training function using CustomTrainer.

        The training function is identified by a Python module path and
        function name, e.g.:

        - module_path: \"my_project.training\"
        - func_name: \"train_fn\"
        """
        return run_custom_training_impl(
            module_path=module_path,
            func_name=func_name,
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

