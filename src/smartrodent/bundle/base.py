"""Shared bundle primitives and the fixed export skeleton (sentinel-rat-ml-pipeline, schema 1).

``BundleExporter.export`` fixes everything but collection and writing: free
the output directory, collect what the manifest and files need into a
scratch directory, build the manifest, then write the bundle. Both committed
exporters (MLflow-registered and Ultralytics-checkpoint) differ only in how
they collect and write; the manifest-building helpers below are shared.
"""

import ast
import inspect
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from pathlib import Path

import onnx
import torch
from torchvision.transforms import v2

TAXON_FIELDS = frozenset(
    {
        "kingdom",
        "phylum",
        "class_name",
        "order",
        "family",
        "genus",
        "species",
        "common_name",
    }
)


class OnnxBundleError(Exception):
    """The registered model cannot be exported as a valid bundle."""


def order_classes(names: Mapping[int, str], taxonomy: Mapping[str, Mapping]) -> list:
    """Return the taxonomy entries in the graph's output order.

    Args:
        names: Output index to label, from the ONNX metadata.
        taxonomy: Label to ``Taxon`` fields.

    Returns:
        One taxon mapping per output index.

    Raises:
        OnnxBundleError: Labels and taxonomy keys differ, or a key is not a Taxon field.
    """
    labels = set(names.values())
    if labels != set(taxonomy):
        raise OnnxBundleError(
            "taxonomy labels must equal the model labels: "
            f"missing {sorted(labels - set(taxonomy))}, "
            f"extra {sorted(set(taxonomy) - labels)}"
        )
    for label, taxon in taxonomy.items():
        unknown = set(taxon) - TAXON_FIELDS
        if unknown:
            raise OnnxBundleError(
                f"Taxon for {label!r} has unknown keys {sorted(unknown)}"
            )
    return [dict(taxonomy[names[index]]) for index in sorted(names)]


def require_free_directory(directory: Path) -> None:
    """Refuse to write a bundle into a directory that already holds something.

    Args:
        directory: Intended bundle directory.

    Raises:
        OnnxBundleError: The directory exists and is not empty.
    """
    if directory.exists() and any(directory.iterdir()):
        raise OnnxBundleError(f"Output directory {directory} is not empty")


def read_metadata(model: onnx.ModelProto) -> dict[str, str]:
    """Read the ONNX metadata.

    Args:
        model: Loaded ONNX model.

    Returns:
        Metadata key to value.
    """
    return {prop.key: prop.value for prop in model.metadata_props}


def read_names(model: onnx.ModelProto) -> dict[int, str]:
    """Read the output index to label mapping from the ONNX metadata.

    Args:
        model: Loaded ONNX model.

    Returns:
        Output index to label.

    Raises:
        OnnxBundleError: The ``names`` metadata is missing or not a mapping.
    """
    metadata = read_metadata(model)
    if "names" not in metadata:
        raise OnnxBundleError("The ONNX file has no 'names' metadata")
    try:
        names = ast.literal_eval(metadata["names"])
    except (ValueError, SyntaxError) as error:
        raise OnnxBundleError(f"Unreadable 'names' metadata: {error}") from error
    if not isinstance(names, dict):
        raise OnnxBundleError("The 'names' metadata must be an index to label map")
    return names


def describe_graph(model: onnx.ModelProto) -> dict:
    """Describe opsets, the single input and the single output of the graph.

    Args:
        model: Loaded ONNX model.

    Returns:
        The manifest's ``opsets``, ``input`` and ``output`` entries.

    Raises:
        OnnxBundleError: The graph does not have exactly one float32 input and output.
    """
    graph = model.graph
    initializers = {tensor.name for tensor in graph.initializer}
    inputs = [i for i in graph.input if i.name not in initializers]
    if len(inputs) != 1 or len(graph.output) != 1:
        raise OnnxBundleError("The graph must have exactly one input and output")
    return {
        "opsets": {(i.domain or "ai.onnx"): i.version for i in model.opset_import},
        "input": _tensor(inputs[0]),
        "output": {**_tensor(graph.output[0]), "score_semantics": "probabilities"},
    }


def describe_transforms(steps: Iterable[v2.Transform]) -> list[dict]:
    """Write transforms as ordered torchvision v2 class names and arguments.

    Args:
        steps: Transforms in the order they are applied.

    Returns:
        The manifest's ``preprocessing`` entries.

    Raises:
        OnnxBundleError: A transform does not keep a constructor argument.
    """
    return [_step(step) for step in steps]


def _tensor(value: onnx.ValueInfoProto) -> dict:
    """Describe name, dtype and shape; dynamic axes become ``None``."""
    tensor_type = value.type.tensor_type
    if tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise OnnxBundleError(f"Tensor {value.name!r} must be float32")
    shape = [
        dim.dim_value if dim.WhichOneof("value") == "dim_value" else None
        for dim in tensor_type.shape.dim
    ]
    return {"name": value.name, "dtype": "float32", "shape": shape}


def _step(step: v2.Transform) -> dict:
    """Write one transform as its class name and constructor arguments.

    Required constructor parameters become ``args``; defaulted ones become
    ``kwargs`` when they differ from the default. Values are read from same-named attributes.
    """
    entry: dict = {"name": type(step).__name__}
    args, kwargs = [], {}
    parameters = inspect.signature(type(step).__init__).parameters
    for name, parameter in parameters.items():
        if name == "self":
            continue
        if not hasattr(step, name):
            raise OnnxBundleError(
                f"{type(step).__name__} keeps no attribute {name!r} to export"
            )
        value = _plain(getattr(step, name))
        if parameter.default is inspect.Parameter.empty:
            args.append(value)
        elif value != parameter.default:
            # An explicit None is written when the default is not None, so the
            # consumer does not silently get the default.
            kwargs[name] = value
    if args:
        entry["args"] = args
    if kwargs:
        entry["kwargs"] = kwargs
    return entry


def _plain(value):
    """Convert torch dtypes and sequences into YAML-safe data."""
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


class BundleExporter(ABC):
    """Write a bundle directory: free the directory, collect, build, then write.

    Args:
        output_directory: New or empty directory receiving the bundle.
    """

    def __init__(self, *, output_directory: Path):
        """Keep the output directory; nothing is read or written until ``export``."""
        self.output_directory = Path(output_directory)

    def export(self) -> Path:
        """Collect what the bundle needs, build its manifest, then write it.

        Returns:
            The bundle directory.

        Raises:
            OnnxBundleError: Any precondition of the bundle is not met; nothing is
                written in that case. The directory is created before ``_write``
                runs, so a ``_write``-time failure can leave it existing, empty.
        """
        require_free_directory(self.output_directory)
        with tempfile.TemporaryDirectory() as scratch:
            collected = self._collect(Path(scratch))
            manifest = self._manifest(collected)
            self.output_directory.mkdir(parents=True, exist_ok=True)
            self._write(collected, manifest)
        return self.output_directory

    @abstractmethod
    def _collect(self, scratch: Path) -> Mapping:
        """Gather everything the manifest and bundle files need, under scratch."""

    @abstractmethod
    def _manifest(self, collected: Mapping) -> dict:
        """Build the full manifest; every graph and taxonomy check happens here."""

    @abstractmethod
    def _write(self, collected: Mapping, manifest: Mapping) -> None:
        """Write the bundle's model.onnx, README.md and config.yaml."""
