"""Run standalone multiview SupCon training, or an Optuna study, from a YAML configuration."""

import argparse
from pathlib import Path

import torch

from smartrodent.logging_setup import log_training_run
from smartrodent.stage_configurations import SupConConfiguration
from smartrodent.stages import SUPCON
from smartrodent.supcon_training import SupConExperiment
from smartrodent.training_studies import StageStudy, is_study_configuration


def _parse_args() -> argparse.Namespace:
    """Parse the positional experiment configuration path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Path to a standalone SupCon YAML configuration"
    )
    return parser.parse_args()


def main() -> None:
    """Run a study for configurations with a tuning section, else the single run."""
    torch.set_float32_matmul_precision("high")
    config = _parse_args().config
    if is_study_configuration(config):
        study = StageStudy.from_yaml(SUPCON, config)
        log_training_run(study.output_directory, study.reference.logging)
        result = study.run()
        for trial in result.results:
            print("Final checkpoint:", trial.last_checkpoint)
        print("Selected checkpoint:", result.selected.best_checkpoint)
    else:
        configuration = SupConConfiguration.from_yaml(config)
        log_training_run(configuration.output_directory, configuration.logging)
        print("Final checkpoint:", SupConExperiment(configuration).run())


if __name__ == "__main__":
    main()
