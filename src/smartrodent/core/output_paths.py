"""Name training outputs: the paths a run writes.

``RunArtifacts`` is the single owner of every published artifact name (S6):
publication (``mlops.tracking``), cards (``core.model_card``) and the bundle
exporters all read names from it instead of each restating the same literal.
"""

from dataclasses import dataclass, field
from pathlib import Path

# MLflow artifact_path a run's published files are logged under; the bundle
# exporter downloads from the same name.
BEST_MODEL_ARTIFACT_DIRECTORY = "best_model"


@dataclass(frozen=True)
class RunArtifacts:
    """Paths shared by the stage writers and input guard.

    Each artifact is an explicit property so IDEs and type checkers see it.
    Always-written artifacts return ``Path``; optional ones return ``None`` when
    disabled.

    Args:
        directory: The stage's output directory.
        onnx: Whether this run exports an ONNX model.
        native: Whether this run writes a native classifier checkpoint.
    """

    directory: Path
    onnx: bool = field(default=False, kw_only=True)
    native: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        """Accept string directories while keeping the instance frozen."""
        object.__setattr__(self, "directory", Path(self.directory))

    @property
    def config(self) -> Path:
        """Return the run configuration path."""
        return self.directory / "config.yaml"

    @property
    def best_checkpoint(self) -> Path:
        """Return the best checkpoint path."""
        return self.directory / "best.ckpt"

    @property
    def last_checkpoint(self) -> Path:
        """Return the last checkpoint path."""
        return self.directory / "last.ckpt"

    @property
    def metrics_csv(self) -> Path:
        """Return the metrics CSV path."""
        return self.directory / "metrics.csv"

    @property
    def hparams_yaml(self) -> Path:
        """Return the hyperparameters YAML path."""
        return self.directory / "hparams.yaml"

    @property
    def card_yaml(self) -> Path:
        """Return the YAML model card path."""
        return self.best_checkpoint.with_suffix(".model_card.yaml")

    @property
    def card_markdown(self) -> Path:
        """Return the Markdown model card path."""
        return self.best_checkpoint.with_suffix(".model_card.md")

    @property
    def onnx_model(self) -> Path | None:
        """Return the ONNX model path, or ``None`` when export is disabled."""
        return self.best_checkpoint.with_suffix(".onnx") if self.onnx else None

    @property
    def native_checkpoint(self) -> Path | None:
        """Return the native checkpoint path, or ``None`` when disabled."""
        return self.best_checkpoint.with_suffix(".pt") if self.native else None

    @property
    def published(self) -> tuple[Path, ...]:
        """Return the files logged to the run's ``best_model/`` artifact folder.

        The best checkpoint, its cards, the run config (so a registered model
        can be exported later, e.g. for its transforms), and any optional
        export — never ``last_checkpoint``, ``metrics_csv`` or ``hparams_yaml``.
        """
        candidates = (
            self.best_checkpoint,
            self.card_yaml,
            self.card_markdown,
            self.config,
            self.onnx_model,
            self.native_checkpoint,
        )
        return tuple(path for path in candidates if path is not None)

    @property
    def paths(self) -> tuple[Path, ...]:
        """Return every file this configuration may write.

        Everything ``published`` names, plus the local-only files it does not.
        """
        # Adding a published artifact means one property above plus one entry
        # in `published`; a local-only one needs only an entry here.
        return (
            *self.published,
            self.last_checkpoint,
            self.metrics_csv,
            self.hparams_yaml,
        )
