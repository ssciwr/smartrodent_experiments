# DVC work deferred by standing rule (never executed in this session)

This session's standing rules forbid touching `dvc.yaml` or anything under `datasets/`. The
items below are changes `dvc.yaml` would need to stay consistent with the refactor, collected as
each phase lands. Apply them yourself when ready; none of them have been applied here.

## From U1 (`training_validation.py` renamed to `settings.py`)

`dvc.yaml` lines 116, 128, 140 (`train_yolo_detector`, `train_yolo_classifier`,
`tune_yolo_classifier` stages) list `src/smartrodent/training_validation.py` as a `deps` entry.
Update each to `src/smartrodent/settings.py`.

## From P1 (empty package root)

No `dvc.yaml` path changes. `cmd`/`deps` are unaffected (scripts still import from concrete
modules, not the package root).

## From P11 (stem sub-packages; also supersedes the U1 renames above)

Every `src/smartrodent/<module>.py` path named in `dvc.yaml`'s `deps` moved. Current `dvc.yaml`
`deps` entries and their replacements:

| `dvc.yaml` stage(s) | Old path | New path |
| --- | --- | --- |
| `create_yolo_detector_dataset`, `create_yolo_classifier_dataset` | `src/smartrodent/yolo_dataset_creation.py` | `src/smartrodent/cropping/yolo_dataset_creation.py` |
| (same two stages) | `src/smartrodent/components.py` | `src/smartrodent/core/config/components.py` |
| (same two stages) | `src/smartrodent/config_loading.py` | `src/smartrodent/core/config/loading.py` |
| `train_yolo_detector`, `train_yolo_classifier`, `tune_yolo_classifier` | `src/smartrodent/yolo_training.py` | `src/smartrodent/training/ultralytics/yolo_training.py` |
| (same three stages) | `src/smartrodent/config_loading.py` | `src/smartrodent/core/config/loading.py` |
| (same three stages) | `src/smartrodent/training_validation.py` (already superseded by the U1 entry above) | `src/smartrodent/core/config/settings.py` |

No `cmd` changes: scripts still take the same positional config argument.

## From TR1 (training.types and training.study extracted from lightning)

No `dvc.yaml` stage currently declares `deps` on any lightning module, so TR1's module moves
(`experiment_results.py`, `hyperparameter_search.py`, `training_studies.py`, `stages.py` removed;
`training/types.py` and `training/study/{search_space,configuration,study}.py` added) need no
`dvc.yaml` change. Flagging only because P4/P6/P7/TR2 will keep moving these same modules.

## From TR2 (training.mlops and training.pipelines)

No `dvc.yaml` stage declares `deps` on any lightning/training module, so again no `dvc.yaml`
change is needed by TR2's moves: `experiment_support.py` and `classifier_champions.py` deleted
(merged into `training/mlops/{tracking,registry}.py`); `two_stage_training.py` deleted (moved to
`training/pipelines/{configuration,pipelines}.py`). `configs/train_supcon_config.yaml`,
`train_classifier_config.yaml` and `train_two_stage_config.yaml` each had a `model_artifact_name`
key removed (D13: no model is pickled, so nothing names a logged model artifact) — this *was*
applied directly to those three config files in this session (configs are ephemeral per
AGENTS.md, so this one is already done, not merely flagged).

## From P3 (curation logic moved out of scripts/ into curation/ modules)

None of the affected stages currently declare `deps` on any library module (only on the script
file and its config), so this is a pre-existing gap, not a regression — but it is now wider,
since each script's actual logic moved to a module `dvc.yaml` still does not track. Add to each
stage's `deps`:

| `dvc.yaml` stage(s) | New `deps` to add |
| --- | --- |
| `filter_animal`, `filter_flying_bird`, `filter_snake` (cmd: `filter_data_vlm.py`) | `src/smartrodent/core/records.py` (script now also uses this directly) |
| `materialize_filtered_data` | `src/smartrodent/core/records.py`, `src/smartrodent/curation/configuration.py`, `src/smartrodent/curation/materialization.py` |
| `reconcile_filtered_data` | `src/smartrodent/core/records.py`, `src/smartrodent/curation/configuration.py`, `src/smartrodent/curation/reconciliation.py` |
| `split_dataset` | `src/smartrodent/core/records.py` |

`downsample_dataset.py` (now delegating to the new `src/smartrodent/curation/configuration.py` and
`src/smartrodent/curation/downsampling.py`) has no `dvc.yaml` stage at all — nothing to update.
No `cmd` changes anywhere: every script still takes the same positional config argument.

## From P4 (lightning.configuration replaces stage_configurations; Ultralytics settings split out)

No `dvc.yaml` stage declares `deps` on any lightning module other than the still-stale
`src/smartrodent/yolo_training.py` (P11 already flagged this path above). P4 adds one further
split under that same still-unapplied rename: `train_yolo_detector`, `train_yolo_classifier` and
`tune_yolo_classifier` (the same three stages as the P11 `yolo_training.py` entry) would also need
`src/smartrodent/training/ultralytics/configuration.py` added to `deps`, since
`UltralyticsSettings`/`MlflowTrackingConfiguration` moved there out of `yolo_training.py`.
`src/smartrodent/training/lightning/stage_configurations.py` → `src/smartrodent/training/lightning/configuration.py`
is not referenced by any `dvc.yaml` stage today, so no entry is needed for that rename itself.

## From U3 (`detectors.py`/`vlm_backends.py` split out; bare names resolve there)

`src/smartrodent/cropping/yolo_dataset_creation.py` split: `Detector`/`SpeciesNetDetector` moved
to `src/smartrodent/cropping/detectors.py`; `_DatasetPaths`/`_build_detector`/`DatasetCreationPlan`
moved to `src/smartrodent/cropping/configuration.py`. `src/smartrodent/curation/vlm_filter.py`
split: `VLMBackend`/`OllamaBackend`/`VllmBackend` moved to
`src/smartrodent/curation/vlm_backends.py`.

| `dvc.yaml` stage(s) | New `deps` to add |
| --- | --- |
| `create_yolo_detector_dataset`, `create_yolo_classifier_dataset` | `src/smartrodent/cropping/detectors.py`, `src/smartrodent/cropping/configuration.py` (replaces the P11 `yolo_dataset_creation.py` entry, which stays but now only covers records/layouts/creation) |
| `filter_animal`, `filter_flying_bird`, `filter_snake` (cmd: `filter_data_vlm.py`) | `src/smartrodent/curation/vlm_backends.py` |

No `cmd` changes.

## From U4 (acquisition: `RecordSource`, `ImageAcquisition`, shared downloader; D9, D11)

`src/smartrodent/acquisition/inaturalist.py` and `lila.py` are deleted. Their retrieval logic
moved to `src/smartrodent/acquisition/sources.py` (`RecordSource`, `InaturalistSource`,
`LilaSource`); their download logic was unified into `src/smartrodent/acquisition/downloader.py`
(`ImageDownloader`) and `src/smartrodent/acquisition/acquisition.py` (`ImageAcquisition`); a new
`src/smartrodent/acquisition/configuration.py` (`AcquisitionPlan`) replaces each class's own
`from_yaml`. The acquisition config schema itself changed (D11): the `data.inaturalist` /
`data.lila` nested sections are gone, replaced by a flat `output_path`/`names`/`source:
{name, parameters}` document — applied directly to `configs/data_config_full.yaml`,
`configs/data_config_lila.yaml`, `configs/data_config_lila_independent_test.yaml` and
`configs/dataset_config_srilanka.yaml` (configs are ephemeral per AGENTS.md, so this one is
already done, not merely flagged).

| `dvc.yaml` stage(s) | Change needed |
| --- | --- |
| `download_inaturalist` | `deps`: drop `scripts/download_inaturalist_data.py` alone; add `src/smartrodent/acquisition/sources.py`, `src/smartrodent/acquisition/downloader.py`, `src/smartrodent/acquisition/acquisition.py`, `src/smartrodent/acquisition/configuration.py`, `src/smartrodent/core/config/output_checks.py`. `params`: `configs/data_config_full.yaml:` lists `data.inaturalist`, which no longer exists in the file — replace with the root-level keys (`output_path`, `names`, `source`, `max_retries`, `backoff_factor`), or track the whole file. |
| `download_lila` | Same `deps` additions as `download_inaturalist`. `params`: `configs/data_config_lila.yaml: [data.lila]` is stale the same way; replace with the root-level keys. |
| `train_yolo_detector`, `train_yolo_classifier`, `tune_yolo_classifier` | A2 also moved `scripts/train_yolo.py`'s and `scripts/tune_yolo.py`'s own inline `shutil.copy2` config snapshot to the shared `snapshot_config`; add `src/smartrodent/core/config/output_checks.py` to `deps` (not previously listed there). |

No `cmd` changes: every script still takes the same positional config argument.

## From U6 (the CLI; `smartrodent/cli.py` replaces every `scripts/*.py`; D12, replaces P9)

Every `scripts/*.py` file is deleted; `smartrodent/cli.py` (one `click` group, one command per
former script) is the single new entry point, installed as the `smartrodent` console script
(`[project.scripts]` in `pyproject.toml`). Every `cmd` line in `dvc.yaml` changes, and every
`deps` entry naming a deleted script must be replaced. This is independent of (and on top of)
the `src/smartrodent/<module>.py` → sub-package renames from P11/U1/U3/U4 that earlier sections
of this document already flagged and that are *still* unapplied in the current `dvc.yaml` (see
below — this phase does not fix those, only the `scripts/*.py` side).

`sample_training_dataset.py`'s `compute_oversampling` moved to
`src/smartrodent/curation/oversampling.py`; `configs/training_dataset_sampler.yaml`'s
`oversampling_rule` was updated from `__main__:compute_oversampling` to
`smartrodent.curation.oversampling:compute_oversampling` directly (configs are ephemeral per
AGENTS.md, so this one is already done, not merely flagged).

| `dvc.yaml` stage | New `cmd` | `deps`: drop | `deps`: add |
| --- | --- | --- | --- |
| `download_inaturalist` | `uv run smartrodent download configs/data_config_full.yaml` | `scripts/download_inaturalist_data.py` | `src/smartrodent/cli.py` (plus the U4 acquisition modules already flagged above) |
| `download_lila` | `uv run smartrodent download configs/data_config_lila.yaml` | `scripts/download_lila_data.py` | `src/smartrodent/cli.py` (plus the same U4 acquisition modules) |
| `filter_animal`, `filter_flying_bird`, `filter_snake` | `uv run smartrodent filter <config>` | `scripts/filter_data_vlm.py` | `src/smartrodent/cli.py`, `src/smartrodent/curation/filtering.py` (plus `src/smartrodent/curation/vlm_backends.py` already flagged under U3). Also add `persist: true` to each of these three stages' `outs` entries while you're in there (B4 in `planning/behavior_fixes.md`): `filter_records` now resumes by skipping a species whose output `records.csv` already exists, but a plain `dvc repro` removes a stage's outputs before rerunning it unless `persist` is set, so the resume check never gets a chance to fire on the documented pipeline path (it only works when the CLI is invoked directly). |
| `materialize_filtered_data` | `uv run smartrodent materialize configs/materialize_filtered_data.yaml` | `scripts/materialize_filtered_data.py` | `src/smartrodent/cli.py` |
| `reconcile_filtered_data` | `uv run smartrodent reconcile configs/reconcile_filtered_data.yaml` | `scripts/reconcile_filtered_data.py` | `src/smartrodent/cli.py`. Also add `persist: true` to this stage's `outs` entry while you're in there (B0 in `planning/behavior_fixes.md`): its output is the tree a person sorts by hand, and without `persist` a plain `dvc repro` removes it before the stage reruns. |
| `split_dataset` | `uv run smartrodent split configs/dataset_splitter.yaml` | `scripts/split_dataset.py` | `src/smartrodent/cli.py`, `src/smartrodent/curation/splitting.py` |
| `sample_training_dataset` | `uv run smartrodent sample configs/training_dataset_sampler.yaml` | `scripts/sample_training_dataset.py` | `src/smartrodent/cli.py`, `src/smartrodent/curation/sampling.py`, `src/smartrodent/curation/oversampling.py` |
| `create_yolo_detector_dataset`, `create_yolo_classifier_dataset` | `uv run smartrodent create-dataset <config>` | `scripts/create_yolo_dataset.py` | `src/smartrodent/cli.py` (the `yolo_dataset_creation.py`/`components.py`/`config_loading.py` entries here are already stale per P11/U3 above — replace with `src/smartrodent/cropping/{yolo_dataset_creation,detectors,configuration}.py` and `src/smartrodent/core/config/{components,loading}.py`) |
| `train_yolo_detector`, `train_yolo_classifier` | `uv run smartrodent train-yolo <config>` | `scripts/train_yolo.py` | `src/smartrodent/cli.py`, `src/smartrodent/core/config/output_checks.py` (A2; see above) |
| `tune_yolo_classifier` | `uv run smartrodent tune-yolo configs/train_yolo_classifier_config.yaml` | `scripts/tune_yolo.py` | `src/smartrodent/cli.py`, `src/smartrodent/core/config/output_checks.py` |

Not currently DVC stages, but their invocation also changes if one is ever added: `train_supcon`
→ `smartrodent train-supcon`, `train_classifier` → `smartrodent train-classifier`,
`train_two_stage` → `smartrodent train-two-stage`, `export_onnx_bundle` → `smartrodent export-onnx`,
`export_ultralytics_bundle` → `smartrodent export-ultralytics`, `downsample_dataset` →
`smartrodent downsample`.

`core/base.py` is also deleted (`Configurable`'s only other implementers,
`DatasetSplitter`/`TrainingDatasetSampler`, lost the inheritance but kept `from_yaml`); no
`dvc.yaml` entry named it, so nothing to update there.

**Before running any of the `uv run smartrodent <command> ...` lines above**: the `smartrodent`
console script (`[project.scripts]` in `pyproject.toml`, added by this phase) is not yet
installed in `.venv` — `.venv/bin/smartrodent` does not exist. Reinstall the project in editable
mode first (`uv sync` or `uv pip install -e .`) so the entry point exists; this session never ran
that reinstall itself, consistent with the standing rule against touching the shared environment
beyond what the refactor's own test suite needs (the test suite exercises the CLI via
`python -m smartrodent.cli`, not the installed script, so it does not need this reinstall to pass).

## Still to come

Every `src/smartrodent/<module>.py` path still named literally in `dvc.yaml` (e.g.
`src/smartrodent/yolo_dataset_creation.py`, `src/smartrodent/yolo_training.py`,
`src/smartrodent/config_loading.py`, `src/smartrodent/components.py`) is stale from P11 onward;
apply the full set of path renames recorded in this document (P11, U1, U3, U4, U6 sections above)
in one pass when you update `dvc.yaml`, rather than one phase at a time, since the paths in the
current `dvc.yaml` have not matched the tree since P11.
