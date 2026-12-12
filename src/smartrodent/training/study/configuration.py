"""Settings of a study: the ``tuning:`` section of a configuration document."""

from collections.abc import Mapping

import optuna
from optuna.pruners import BasePruner, NopPruner
from optuna.samplers import BaseSampler
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from smartrodent.core.config.components import ComponentSpec
from smartrodent.core.config.settings import (
    Count,
    Flag,
    MappingInput,
    Nonblank,
    PositiveNumber,
    parse_settings,
    settings_dict,
)


@dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class StudyConfiguration:
    """Settings of a ``tuning:`` section. The direction follows the tracked mode.

    Args:
        study_name: Optuna study name, also the resume key in persistent storage.
        storage: Optuna storage URL, e.g. ``sqlite:///optuna.db``; null is in-memory.
        n_trials: Trials to run in this invocation (Optuna semantics).
        sampler: Sampler class (in ``optuna.samplers``) and its parameters.
        pruner: Pruner class (in ``optuna.pruners``) and its parameters, or null for
            no pruning.
        load_if_exists: Resume an existing study of the same name.
        timeout: Optional wall-clock budget in seconds for this invocation.
    """

    study_name: Nonblank
    storage: Nonblank | None
    n_trials: Count
    sampler: MappingInput[ComponentSpec]
    pruner: MappingInput[ComponentSpec] | None
    load_if_exists: Flag = False
    timeout: PositiveNumber | None = None

    def __post_init__(self):
        """Construct the sampler and pruner once, so bad settings fail before training."""
        self.build_sampler()
        self.build_pruner()

    @classmethod
    def from_mapping(cls, values: Mapping) -> "StudyConfiguration":
        """Parse a ``tuning:`` section.

        Args:
            values: Study settings mapping.

        Returns:
            Validated settings.
        """
        return parse_settings(cls, values)

    def to_dict(self) -> dict:
        """Return YAML-compatible settings including defaulted keys."""
        return settings_dict(self)

    def build_sampler(self) -> BaseSampler:
        """Return a new configured sampler."""
        return self.sampler.build(optuna.samplers, BaseSampler)

    def build_pruner(self) -> BasePruner:
        """Return a new configured pruner; no pruner configured means never prune."""
        if self.pruner is None:
            return NopPruner()
        else:
            return self.pruner.build(optuna.pruners, BasePruner)
