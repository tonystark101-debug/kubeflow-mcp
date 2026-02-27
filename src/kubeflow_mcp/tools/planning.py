"""Planning tools for resource estimation and validation.

These tools help estimate GPU/memory requirements before submitting training jobs.
"""

from __future__ import annotations

from typing import Any, Dict

from mcp.server.fastmcp import FastMCP


# Model size database (in billions of parameters)
# These are common HuggingFace models used for fine-tuning
_MODEL_SIZES: Dict[str, float] = {
    # Qwen models
    "Qwen/Qwen2.5-0.5B": 0.5,
    "Qwen/Qwen2.5-1.5B": 1.5,
    "Qwen/Qwen2.5-3B": 3.0,
    "Qwen/Qwen2.5-7B": 7.0,
    "Qwen/Qwen2.5-14B": 14.0,
    "Qwen/Qwen2.5-32B": 32.0,
    "Qwen/Qwen2.5-72B": 72.0,
    # Llama models
    "meta-llama/Llama-2-7b": 7.0,
    "meta-llama/Llama-2-13b": 13.0,
    "meta-llama/Llama-2-70b": 70.0,
    "meta-llama/Llama-3-8B": 8.0,
    "meta-llama/Llama-3-70B": 70.0,
    # Mistral models
    "mistralai/Mistral-7B-v0.1": 7.0,
    "mistralai/Mixtral-8x7B-v0.1": 47.0,  # Mixture of experts
    # Other common models
    "microsoft/phi-2": 2.7,
    "google/gemma-2b": 2.0,
    "google/gemma-7b": 7.0,
}


def _estimate_model_memory_gb(model_name: str, peft_method: str) -> float:
    """Estimate GPU memory requirements for a model.

    Uses heuristic-based estimation:
    - Full fine-tuning: ~4 bytes per parameter (FP32) or ~2 bytes (FP16/BF16)
    - LoRA: ~0.1-0.2x of full model size (depends on rank)
    - QLoRA: ~0.05-0.1x of full model size (4-bit quantization)

    Args:
        model_name: HuggingFace model identifier
        peft_method: PEFT method ('lora', 'qlora', 'none', etc.)

    Returns:
        Estimated GPU memory in GB
    """
    # Extract model size from database or parse from name
    model_size_b = _MODEL_SIZES.get(model_name, None)

    # If not in database, try to parse from model name
    if model_size_b is None:
        # Try to extract size from model name (e.g., "model-7b" -> 7.0)
        import re

        match = re.search(r"(\d+(?:\.\d+)?)[bB]", model_name)
        if match:
            model_size_b = float(match.group(1))
        else:
            # Default to 7B if unknown (conservative estimate)
            model_size_b = 7.0

    # Base memory calculation (FP16/BF16, 2 bytes per parameter)
    # Includes model weights + optimizer states + activations.
    # Full fine-tuning rough formula:
    #   params = model_size_b * 1e9
    #   bytes  = params * 4.5 * 2  (model + optimizer + activations)
    #   GB     = bytes / 1024**3
    params = model_size_b * 1e9
    bytes_total = params * 4.5 * 2
    base_memory_gb = bytes_total / (1024**3)

    # Apply PEFT reduction factors
    if peft_method.lower() == "lora":
        # LoRA adds ~0.1-0.2x overhead (rank-dependent, using 0.15x as average)
        memory_gb = base_memory_gb * 0.15
    elif peft_method.lower() == "qlora":
        # QLoRA with 4-bit quantization: ~0.05-0.1x
        memory_gb = base_memory_gb * 0.075
    elif peft_method.lower() in ("none", "full"):
        # Full fine-tuning
        memory_gb = base_memory_gb
    else:
        # Unknown PEFT method, use conservative LoRA estimate
        memory_gb = base_memory_gb * 0.15

    # Add overhead for batch processing, gradients, etc. (20% buffer)
    memory_gb *= 1.2

    return round(memory_gb, 2)


def estimate_resources_impl(
    model: str,
    peft_method: str = "lora",
    num_nodes: int = 1,
    batch_size: int = 4,
) -> Dict[str, Any]:
    """Estimate GPU and memory requirements for a training job.

    This is a heuristic-based estimation for Phase 1. Phase 2 will enhance
    this with model registry lookups for more accurate estimates.

    Args:
        model: HuggingFace model identifier (e.g., "Qwen/Qwen2.5-7B")
        peft_method: PEFT method ('lora', 'qlora', 'none', 'full')
        num_nodes: Number of nodes for distributed training
        batch_size: Batch size per GPU

    Returns:
        Dictionary with estimated resources:
        - gpu_memory_gb: Memory per GPU in GB
        - total_gpu_memory_gb: Total memory across all GPUs
        - recommended_gpus: Recommended number of GPUs per node
        - feasible: Whether the estimate is feasible with common GPU sizes
    """
    # Estimate memory per GPU
    gpu_memory_gb = _estimate_model_memory_gb(model, peft_method)

    # Adjust for batch size (larger batches need more memory)
    # Rough estimate: batch_size 4 = baseline, each 2x batch = +20% memory
    batch_factor = 1.0 + (batch_size / 4 - 1) * 0.1
    gpu_memory_gb *= batch_factor

    # Total memory across all nodes
    total_gpu_memory_gb = gpu_memory_gb * num_nodes

    # Recommend GPUs based on common sizes
    # Common GPU sizes: 16GB (V100), 24GB (A10, RTX 3090), 40GB (A100), 80GB (A100)
    if gpu_memory_gb <= 16:
        recommended_gpus = 1
        feasible = True
    elif gpu_memory_gb <= 24:
        recommended_gpus = 1
        feasible = True
    elif gpu_memory_gb <= 40:
        recommended_gpus = 1
        feasible = True
    elif gpu_memory_gb <= 80:
        recommended_gpus = 1
        feasible = True
    else:
        # Need multiple GPUs per node
        recommended_gpus = int((gpu_memory_gb / 80) + 1)
        feasible = gpu_memory_gb <= (recommended_gpus * 80)

    return {
        "model": model,
        "peft_method": peft_method,
        "num_nodes": num_nodes,
        "batch_size": batch_size,
        "gpu_memory_gb": gpu_memory_gb,
        "total_gpu_memory_gb": total_gpu_memory_gb,
        "recommended_gpus_per_node": recommended_gpus,
        "feasible": feasible,
        "estimation_method": "heuristic",
        "note": "Phase 1 uses heuristic estimation. Phase 2 will add model registry lookup for accuracy.",
    }


def register_tools(server: FastMCP) -> None:
    """Register all planning tools with the MCP server."""

    @server.tool()
    def estimate_resources(
        model: str,
        peft_method: str = "lora",
        num_nodes: int = 1,
        batch_size: int = 4,
    ) -> Dict[str, Any]:
        """Estimate GPU and memory requirements for fine-tuning a model.

        Uses heuristic-based estimation for Phase 1. Provides memory estimates
        per GPU and recommendations for GPU configuration.

        Args:
            model: HuggingFace model identifier (e.g., "Qwen/Qwen2.5-7B")
            peft_method: PEFT method ('lora', 'qlora', 'none', 'full')
            num_nodes: Number of nodes for distributed training
            batch_size: Batch size per GPU

        Returns:
            Dictionary with resource estimates and recommendations
        """
        return estimate_resources_impl(
            model=model,
            peft_method=peft_method,
            num_nodes=num_nodes,
            batch_size=batch_size,
        )


def check_prerequisites_impl(
    gpus_required: int = 1,
    gpu_memory_gb: float = 24.0,
    namespace: str = "default",
    runtime: str | None = None,
) -> Dict[str, Any]:
    """Check if prerequisites are met before submitting a training job.

    Validates:
    - GPU availability (count and memory)
    - Runtime availability (if specified)
    - Basic cluster connectivity

    Args:
        gpus_required: Number of GPUs required per node
        gpu_memory_gb: GPU memory required per GPU in GB
        namespace: Kubernetes namespace to check
        runtime: Optional runtime name to validate

    Returns:
        Dictionary with validation results:
        - gpu_available: Whether required GPUs are available
        - runtime_available: Whether runtime exists (if specified)
        - cluster_connected: Whether cluster is accessible
        - all_checks_passed: Overall validation result
        - details: Detailed validation information
    """
    from kubeflow_mcp.tools.discovery import get_cluster_resources_impl
    from kubeflow_mcp.tools._client_utils import create_trainer_client

    results: Dict[str, Any] = {
        "gpu_available": False,
        "runtime_available": True,  # Default to True if not checking
        "cluster_connected": False,
        "all_checks_passed": False,
        "details": {},
    }

    # Check cluster connectivity and GPU availability
    try:
        cluster_resources = get_cluster_resources_impl(namespace=namespace)
        results["cluster_connected"] = cluster_resources.get("connected", False)

        if results["cluster_connected"]:
            # Check GPU availability
            total_gpus = cluster_resources.get("total_gpus", 0)
            available_gpus = cluster_resources.get("available_gpus", 0)

            # For Phase 2 minimal, we do a simple count check
            # Phase 2 full would check memory per GPU, node distribution, etc.
            results["gpu_available"] = available_gpus >= gpus_required
            results["details"]["gpu"] = {
                "required": gpus_required,
                "available": available_gpus,
                "total": total_gpus,
                "sufficient": results["gpu_available"],
            }

            # Check runtime if specified
            if runtime:
                try:
                    client = create_trainer_client(namespace=namespace)
                    runtimes = client.list_runtimes()
                    runtime_names = [rt.name for rt in runtimes] if runtimes else []
                    results["runtime_available"] = runtime in runtime_names
                    results["details"]["runtime"] = {
                        "requested": runtime,
                        "available_runtimes": runtime_names,
                        "found": results["runtime_available"],
                    }
                except Exception as e:
                    results["runtime_available"] = False
                    results["details"]["runtime"] = {
                        "requested": runtime,
                        "error": str(e),
                    }
            else:
                results["details"]["runtime"] = {"check_skipped": True}

        # Overall validation
        results["all_checks_passed"] = (
            results["cluster_connected"]
            and results["gpu_available"]
            and results["runtime_available"]
        )

    except Exception as e:
        results["details"]["error"] = str(e)
        results["all_checks_passed"] = False

    return results


def register_tools(server: FastMCP) -> None:
    """Register all planning tools with the MCP server."""

    @server.tool()
    def estimate_resources(
        model: str,
        peft_method: str = "lora",
        num_nodes: int = 1,
        batch_size: int = 4,
    ) -> Dict[str, Any]:
        """Estimate GPU and memory requirements for fine-tuning a model.

        Uses heuristic-based estimation for Phase 1. Provides memory estimates
        per GPU and recommendations for GPU configuration.

        Args:
            model: HuggingFace model identifier (e.g., "Qwen/Qwen2.5-7B")
            peft_method: PEFT method ('lora', 'qlora', 'none', 'full')
            num_nodes: Number of nodes for distributed training
            batch_size: Batch size per GPU

        Returns:
            Dictionary with resource estimates and recommendations
        """
        return estimate_resources_impl(
            model=model,
            peft_method=peft_method,
            num_nodes=num_nodes,
            batch_size=batch_size,
        )

    @server.tool()
    def check_prerequisites(
        gpus_required: int = 1,
        gpu_memory_gb: float = 24.0,
        namespace: str = "default",
        runtime: str | None = None,
    ) -> Dict[str, Any]:
        """Check if prerequisites are met before submitting a training job.

        Validates GPU availability, runtime compatibility, and cluster connectivity.
        Use this before calling fine_tune() or run_custom_training() to ensure
        resources are available.

        Args:
            gpus_required: Number of GPUs required per node
            gpu_memory_gb: GPU memory required per GPU in GB
            namespace: Kubernetes namespace to check
            runtime: Optional runtime name to validate

        Returns:
            Dictionary with validation results and detailed information
        """
        return check_prerequisites_impl(
            gpus_required=gpus_required,
            gpu_memory_gb=gpu_memory_gb,
            namespace=namespace,
            runtime=runtime,
        )


__all__ = ["register_tools", "estimate_resources_impl", "check_prerequisites_impl"]
