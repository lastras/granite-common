# SPDX-License-Identifier: Apache-2.0

__doc__ = """
Support for embedded adapters in Granite Switch models.

Provides functions to discover and load adapters that are embedded directly
in model checkpoints via adapter_index.json.
"""

# Standard
import json
import pathlib
from typing import Any


def load_adapter_index(model_path: str | pathlib.Path) -> dict[str, Any] | None:
    """Load adapter_index.json from a model directory.

    Granite Switch models contain an adapter_index.json file that maps
    intrinsic names to embedded adapters and their control tokens.

    :param model_path: Path to model directory (local path or HuggingFace model ID)

    :returns: Parsed adapter_index.json contents, or None if file doesn't exist

    Example:
        >>> index = load_adapter_index("./granite-with-all-aloras")
        >>> index["adapters"][0]["intrinsic_name"]
        'answerability'
    """
    if isinstance(model_path, str):
        model_path = pathlib.Path(model_path)

    # Check if this is a local path
    if model_path.exists() and model_path.is_dir():
        adapter_index_path = model_path / "adapter_index.json"
        if adapter_index_path.exists():
            with open(adapter_index_path, encoding="utf-8") as f:
                return json.load(f)
        return None

    # If not a local path, might be a HuggingFace model ID
    # Try to download adapter_index.json from HF Hub
    try:
        # Third Party
        import huggingface_hub

        # Try to download just the adapter_index.json file
        try:
            file_path = huggingface_hub.hf_hub_download(
                repo_id=str(model_path),
                filename="adapter_index.json",
                repo_type="model",
            )
            with open(file_path, encoding="utf-8") as f:
                return json.load(f)
        except (
            huggingface_hub.utils.EntryNotFoundError,
            huggingface_hub.utils.RepositoryNotFoundError,
        ):
            # File doesn't exist in this model, or model doesn't exist
            return None
    except ImportError:
        # huggingface_hub not available
        return None


def get_embedded_io_yaml(
    model_path: str | pathlib.Path, intrinsic_name: str
) -> pathlib.Path | None:
    """Get path to io.yaml for an embedded adapter.

    Granite Switch models store io.yaml files in io_configs/{intrinsic_name}/io.yaml.

    :param model_path: Path to model directory
    :param intrinsic_name: Name of the intrinsic

    :returns: Path to io.yaml file, or None if not found

    Example:
        >>> io_yaml = get_embedded_io_yaml("./granite-with-all-aloras", "answerability")
        >>> io_yaml.exists()
        True
    """
    if isinstance(model_path, str):
        model_path = pathlib.Path(model_path)

    # Check if this is a local path
    if model_path.exists() and model_path.is_dir():
        io_yaml_path = model_path / "io_configs" / intrinsic_name / "io.yaml"
        if io_yaml_path.exists():
            return io_yaml_path
        return None

    # If not a local path, might be a HuggingFace model ID
    try:
        # Third Party
        import huggingface_hub

        # Try to download the io.yaml file from HF Hub
        try:
            file_path = huggingface_hub.hf_hub_download(
                repo_id=str(model_path),
                filename=f"io_configs/{intrinsic_name}/io.yaml",
                repo_type="model",
            )
            return pathlib.Path(file_path)
        except (
            huggingface_hub.utils.EntryNotFoundError,
            huggingface_hub.utils.RepositoryNotFoundError,
        ):
            # File doesn't exist, or model doesn't exist
            return None
    except ImportError:
        # huggingface_hub not available
        return None
