# SmartRodent experiments
This repository contains Python tools for acquiring, reviewing, preparing, and learning from wildlife images, with a focus on rodents, snakes, birds, and other small animals. The repository contains an iNaturalist/LILA data workflow (download, filtering), SpeciesNet-assisted YOLO
dataset creation, an Ultralytics detector and classifier trainer, and independent PyTorch
supervised-contrastive (SupCon) and cross-entropy (CE) training workflows. The
SupCon and CE stages run either once or as Optuna hyperparameter studies. The Ultralytics
trainers use the Optuna workflows provided by Ultralytics.

## Contents

- [Installation](#installation)
- [Repository layout and library overview](#repository-layout-and-library-overview)
- [For developers: Project structure](#for-developers-project-structure)
- [CLI reference](#cli-reference)
- [Configuration guide](#configuration-guide)
- [Dataset workflow](#dataset-workflow)
- [Training workflows](#training-workflows)
- [Hyperparameter studies with Optuna](#hyperparameter-studies-with-optuna)
- [Checkpoints, results, and model cards](#checkpoints-results-and-model-cards)
- [DVC workflow](#dvc-workflow)
- [MLflow workflow](#mlflow-workflow)
- [Testing](#testing)
- [Troubleshooting and limitations](#troubleshooting-and-limitations)

## Installation

The project declares **Python >=3.12** in
[`pyproject.toml`](pyproject.toml) and uses [uv](https://docs.astral.sh/uv/).
Run commands from the repository root with the project installed in editable
mode in an activated virtual environment. `uv sync` installs this project in
editable mode by default.

For the CLI workflows documented here, install the `experiments` extra, which
provides DVC, MLflow, and Optuna:

```bash
uv sync --extra experiments
source .venv/bin/activate
```

For development and coverage reporting:

```bash
uv sync --extra experiments --extra dev
source .venv/bin/activate
```

The documented environment includes MLflow and Optuna even when tracking is
disabled and no study is configured: some package imports depend on them, and
the SupCon and classifier training commands import the study modules. A
base-only `uv sync` does not select the `experiments` extra.

| Extra | Purpose |
| --- | --- |
| `experiments` | DVC, MLflow, and Optuna. |
| `dev` | pytest, Hypothesis, coverage, ruff, and test helpers. |
| `jupyter` | IPython kernel support for notebooks. |
| `ollama` | Ollama client extra; the client is also a runtime dependency. The Ollama server is separate. |
| `vllm` | Pinned local vLLM inference backend; needs a compatible GPU/software stack. |
| `all` | All declared extras, including the heavyweight inference backends. |

Add extras together when syncing an environment, for example
`uv sync --extra experiments --extra dev --extra jupyter`. The vLLM pin has a
resolver workaround documented in `pyproject.toml`:

```bash
# Optional: only for a workflow using the vLLM backend.
uv pip install "vllm==0.28.0" --torch-backend=auto
```

This may change the PyTorch stack; use a suitable environment rather than
installing every optional backend indiscriminately. Ollama-backed filtering
requires a running Ollama service. SpeciesNet, Ultralytics, and VLM workflows
may download model weights if they are not already available locally. CUDA
settings in the sample training configs require an available CUDA device;
choose `device: cpu` for CPU execution of the modern training workflows.

[`requirements_processing.txt`](requirements_processing.txt) and
[`requirements_ammico.txt`](requirements_ammico.txt) contain optional legacy
notebook/processing tools. They are not part of the main locked environment;
install one only when its separate workflow needs it.

## Repository layout and library overview

```text
configs/                 YAML parameters, training examples, model-card template
src/smartrodent/          Reusable Python library, including the `smartrodent` CLI (cli.py)
notebooks/               Exploration and representation evaluation
tests/                   Unit, property-based, and opt-in integration tests
datasets/                Original images and intermediate/final datasets
dvc.yaml                 Declared data-processing and Ultralytics stage graph
pyproject.toml, uv.lock   Package metadata, extras, and dependency lockfile
```

Dataset directories and existing experiment outputs are not scratch space.
Choose output paths deliberately; direct commands perform real writes, and
rerunning training in an existing directory can replace its active artifacts.

### Library map

Import reusable APIs from `smartrodent` modules; `cli.py` is the only entry point (U6).

| Module(s) under `src/smartrodent/` | Responsibility and main APIs |
| --- | --- |
| [`acquisition/sources.py`](src/smartrodent/acquisition/sources.py) | `RecordSource` (U4): retrieves one name's eligible records, not its images; bare source names in an acquisition configuration resolve here. `InaturalistSource` (observation selection, metadata, caching, retries) and `LilaSource` (license-aware camera-trap selection using LILA metadata and taxonomy). |
| [`acquisition/downloader.py`](src/smartrodent/acquisition/downloader.py) | `ImageDownloader` (U4, A1): the one place that downloads an image — reuses an existing file, skips a permanently missing one (B5) instead of failing, and writes atomically (B7). Shared by every source. |
| [`acquisition/acquisition.py`](src/smartrodent/acquisition/acquisition.py) | `ImageAcquisition` (U4): owns one source's output tree — retrieves every configured name's records before downloading any image, then downloads with `ImageDownloader`, dropping rows whose image is gone. |
| [`acquisition/configuration.py`](src/smartrodent/acquisition/configuration.py) | `AcquisitionPlan` (U4, D11): the `source: {name, parameters}` block plus `output_path`/`names`/download retry settings; `build()` constructs the source (with `output_path` supplied automatically) and the downloader into an `ImageAcquisition`. |
| [`vlm_filter.py`](src/smartrodent/curation/vlm_filter.py) | `VLMFilter`: annotate per-species image records with a VLM's schema-constrained answers without modifying originals. |
| [`vlm_backends.py`](src/smartrodent/curation/vlm_backends.py) | `VLMBackend`, `OllamaBackend`, `VllmBackend` (U3): bare backend names in a filter configuration resolve here, not in `vlm_filter.py`. |
| [`curation/filtering.py`](src/smartrodent/curation/filtering.py) | `filter_records` (U6): the `filter` command's orchestration — discover, anchor, run the configured `VLMFilter`, relativize and write, including bypassed species. |
| [`dataset_splitting.py`](src/smartrodent/curation/dataset_splitting.py) | `DatasetSplitter` and `TrainingDatasetSampler`: split metadata and sample training rows. |
| [`curation/splitting.py`](src/smartrodent/curation/splitting.py) | `split_records` (U6): the `split` command's orchestration — discover per-species CSVs by glob, run the configured `DatasetSplitter`, relativize and write. |
| [`curation/sampling.py`](src/smartrodent/curation/sampling.py) | `sample_records` (U6): the `sample` command's orchestration — run the configured `TrainingDatasetSampler`, relativize and write, and snapshot the config plus the oversampling rule's source file. |
| [`curation/oversampling.py`](src/smartrodent/curation/oversampling.py) | `compute_oversampling` (U6): the default oversampling rule, named by configs as `smartrodent.curation.oversampling:compute_oversampling`; moved here from the deleted `sample_training_dataset.py` script so it has a stable module path once there is no more `__main__`. |
| [`curation/configuration.py`](src/smartrodent/curation/configuration.py) | `DownsamplingConfiguration`, `MaterializationConfiguration`, `ReconciliationConfiguration`: typed, behaviour-frozen settings built from a command's loaded YAML mapping (a missing required key still raises `KeyError`). |
| [`curation/materialization.py`](src/smartrodent/curation/materialization.py) | `materialize`: partition a kept/rejected species tree and symlink its images, built on `core.records`. |
| [`curation/reconciliation.py`](src/smartrodent/curation/reconciliation.py) | `reconcile`: record human corrections to a materialized kept/rejected tree, built on `core.records`. |
| [`curation/downsampling.py`](src/smartrodent/curation/downsampling.py) | `downsample`: cap each species' record count by random sampling, built on `core.records`. |
| [`yolo_dataset_creation.py`](src/smartrodent/cropping/yolo_dataset_creation.py) | `YoloDatasetCreator` (split records + a `Detector` + `DetectorLayout`/`ClassifierLayout`). |
| [`cropping/detectors.py`](src/smartrodent/cropping/detectors.py) | `Detector`, `SpeciesNetDetector` (U3): bare detector names in a dataset-creation configuration resolve here, not in `yolo_dataset_creation.py`. |
| [`cropping/configuration.py`](src/smartrodent/cropping/configuration.py) | `DatasetCreationPlan` (U3): creates a list of datasets with one shared detector and layout. |
| [`datasets.py`](src/smartrodent/training/lightning/datasets.py) | `ImageDataset`, `MultiViewImageDataset`, `collate_views`: class mappings, image indexing, and two-view batching. |
| [`config_loading.py`](src/smartrodent/core/config/loading.py) | YAML loading with the study tags (`load_yaml`, `parse_yaml`) and plain section lookup (`load_section`). |
| [`components.py`](src/smartrodent/core/config/components.py) | `ComponentSpec`: a class or function chosen by name (or `module:attr`) plus its parameters, e.g. Optuna samplers or dataset creators. |
| [`settings.py`](src/smartrodent/core/config/settings.py) | Shared configuration schemas, parsing, and serialization. |
| [`ultralytics/configuration.py`](src/smartrodent/training/ultralytics/configuration.py) | `UltralyticsSettings`, `MlflowTrackingConfiguration`: validated train/tune/export arguments, checked against Ultralytics' own config validation. |
| [`yolo_training.py`](src/smartrodent/training/ultralytics/yolo_training.py) | `UltralyticsTrainer` (`task: detect \| classify`): one wrapper around Ultralytics train/tune/export, per-task strategies (`DetectTask`, `ClassifyTask`) and a `PerClassMetricsRecorder` that writes `per_class_metrics.csv`. |
| [`encoders.py`](src/smartrodent/training/lightning/encoders.py), [`yolo_encoder.py`](src/smartrodent/training/lightning/yolo_encoder.py) | The plain-PyTorch `Encoder` interface (`build_encoder`), `FreezePolicy`, random `Reinitialization`, `preflight_encoders`; `YoloEncoder` exposes a YOLO classification backbone's pooled features without hooks and can export a native model. |
| [`transforms.py`](src/smartrodent/core/transforms.py), [`metrics.py`](src/smartrodent/training/lightning/metrics.py), [`training_optimization.py`](src/smartrodent/training/lightning/training_optimization.py), [`output_paths.py`](src/smartrodent/core/output_paths.py), [`output_checks.py`](src/smartrodent/core/config/output_checks.py) | Fixed preprocessing plus configured augmentations, sklearn metrics and their registry identity, optimizer and scheduler phases, `RunArtifacts` (P7, S6: the single owner of every published artifact name — publication, cards and the bundle exporter read names from it), `validate_output_paths` (the output and input path protections), and `snapshot_config` (U4, A2: copies a YAML configuration into its output directory; called by the acquisition, `train-yolo` and `tune-yolo` commands). |
| [`supcon_task.py`](src/smartrodent/training/lightning/supcon_task.py), [`classifier_task.py`](src/smartrodent/training/lightning/classifier_task.py) | Lightning modules `SupConTask` (with `SupConData`) and `ClassifierTask`. |
| [`stage_runner.py`](src/smartrodent/training/lightning/stage_runner.py), [`stage_experiment.py`](src/smartrodent/training/lightning/stage_experiment.py) | `StageRunner` (Lightning trainer, checkpointing, early stopping, loggers, native export) and the shared experiment flow. |
| [`configuration.py`](src/smartrodent/training/lightning/configuration.py) | `StageConfiguration` base (declares `objective` and `encoder`), `SupConConfiguration`, `ClassifierConfiguration`. The base of lightning (S4): imports neither the runner nor the tasks, which import it instead. |
| [`supcon_training.py`](src/smartrodent/training/lightning/supcon_training.py), [`classifier_training.py`](src/smartrodent/training/lightning/classifier_training.py) | `SupConExperiment`, `ClassifierExperiment`; both satisfy `study.Trainable` through classmethods inherited from `StageExperiment`. |
| [`pipelines/configuration.py`](src/smartrodent/training/pipelines/configuration.py) | `TwoStageConfiguration`, `SharedData`, `StageStudies`: the two-stage pipeline's settings. |
| [`pipelines/pipelines.py`](src/smartrodent/training/pipelines/pipelines.py) | `run_stage`, `run_stage_from_yaml`, `run_two_stage` (functions, not classes, D16); `TwoStagePlan`, `TwoStageResult`: encoder selection, then a classifier run or study. |
| [`mlops/configuration.py`](src/smartrodent/training/mlops/configuration.py) | `MlflowConfiguration`: tracking and registry settings, shared by every stage. |
| [`mlops/tracking.py`](src/smartrodent/training/mlops/tracking.py) | `Tracking`: opens, populates and closes one stage's MLflow run; `git_commit()`, `best_effort_git_commit()`. |
| [`mlops/registry.py`](src/smartrodent/training/mlops/registry.py) | `ModelRegistry`: registers a run's `best_model/` folder as a version (no model is pickled, D13) and compares/promotes the classifier champion. |
| [`types.py`](src/smartrodent/training/types.py) | `TrainingResult`, `Objective`, `TrialConfigurationError`: cross-framework training outputs, shared by every training block. |
| [`study/search_space.py`](src/smartrodent/training/study/search_space.py) | `SearchSpace`: named Optuna distributions declared by `!suggest-float`, `!suggest-int`, and `!suggest-categorical` tags, including `!coupled` values that follow a categorical choice; `reject_search_tags()` for single-run documents. |
| [`study/configuration.py`](src/smartrodent/training/study/configuration.py) | `StudyConfiguration`: the `tuning:` section's settings. |
| [`study/study.py`](src/smartrodent/training/study/study.py) | `Study`, `Trainable`, `StudyResult`: trainer-independent Optuna studies that run, rank, and report trials of one search space, driving any framework through the `Trainable` protocol alone (D16). |
| [`onnx_export.py`](src/smartrodent/training/lightning/onnx_export.py) | `OnnxExporter`: one Torch ONNX path for CE classifiers (probabilities) and SupCon encoders (features). |
| [`bundle/base.py`](src/smartrodent/bundle/base.py) | `BundleExporter` (U5, A3): fixes `export()` to free the directory, collect, build the manifest, then write; only collection and writing differ per exporter. `OnnxBundleError`, `order_classes`, `require_free_directory`, `describe_graph`, `describe_transforms` and the other manifest-building helpers both exporters share. |
| [`bundle/configuration.py`](src/smartrodent/bundle/configuration.py) | `OnnxBundleConfiguration`, `UltralyticsBundleConfiguration`: typed settings for the two export commands, built from their loaded YAML mapping. |
| [`onnx_bundle.py`](src/smartrodent/bundle/onnx_bundle.py) | `OnnxBundleExporter(BundleExporter)`: write the registered MLflow classifier as a `sentinel-rat-ml-pipeline` bundle (schema 1) with a per-class taxonomy. |
| [`ultralytics_bundle.py`](src/smartrodent/bundle/ultralytics_bundle.py) | `UltralyticsBundleExporter(BundleExporter)`: export an Ultralytics classifier or detector `best.pt` as a bundle, with a generated model card. |
| [`model_card.py`](src/smartrodent/core/model_card.py) | Template loading, training-card population, YAML/Markdown rendering and writing. |
| [`eval.py`](src/smartrodent/evaluation/eval.py) | `EvaluationImages`, `FeatureExtractor(encoder, projector)`, `EvaluationFeatures`, `TsneComparison`: fixed-subset representation evaluation; the encoder is called directly. |
| [`records.py`](src/smartrodent/core/records.py) | `discover`, `read`, `anchor`, `relativize`, `write`: reusable primitives for the species-record-tree convention (`<species>/records.csv`, `image_path` relative to the shared dataset root), composable with each caller's own discovery pattern and resolution strictness. Used by the five curation commands (materialize/reconcile/filter/split/downsample); `cropping/yolo_dataset_creation.py` still carries its own equivalent logic, unreplaced for now. |
| [`http_session.py`](src/smartrodent/acquisition/http_session.py) | `retrying_session`: a `requests` session that retries 429/5xx responses and dropped connections, used by both downloaders. |
| [`logging_setup.py`](src/smartrodent/core/logging_setup.py) | Console and log-file output of the entry points: `log_to_console_and_file` (the download command), `log_training_run` (the three modern training commands; writes `training.log` into the run's output directory), and `LoggingConfiguration`/`ConsoleNoiseFilter` for the `logging.suppress` regexes that hide console messages but keep them in the file. Library classes add no handlers. |
| [`__init__.py`](src/smartrodent/__init__.py) | Empty package root; every module is imported directly so importing one stem never pulls in another stem's dependencies. |
| [`cli.py`](src/smartrodent/cli.py) | The `smartrodent` console script (U6, D12): one `click` command per pipeline step (replaces the former `scripts/*.py`); each command imports its own stem only once it runs (S1), so `import smartrodent.cli` alone loads no stem's dependencies. |

Some data-processing commands also contain workflow-specific pandas/file
operations. The modern training commands delegate training to the library.

## For developers: Project structure

The diagrams below describe `src/smartrodent/` and the CLI commands that drive it.
They are derived from the package's import statements and class definitions;
update them when modules, public classes, or their relationships change.

### Module dependencies

Arrows point from the importing module to the imported module.

#### CLI commands and their library entry points

Each command is a thin entry point that delegates to a few library modules
(U6: `cli.py` "defines the interface and nothing else"). `downsample`
delegates its sampling and writing to `curation.downsampling`; `filter` and
`split` delegate their own orchestration to `curation.{filtering,splitting}`,
which read and write through `core.records`'s
discover/read/anchor/relativize/write primitives, the same primitives
`curation.materialization` and `curation.reconciliation` use (those two keep
their own directory-iteration loop themselves — a species directory without
a records.csv must raise, not be silently skipped). `sample` delegates to
`curation.sampling`, which reads/writes with plain `pandas`/`os.path`
instead, since its oversampling rule works on full split frames rather than
a records tree.

```mermaid
flowchart LR
    subgraph cli["smartrodent/cli.py (U6)"]
        s_inat[download]
        s_filter[filter]
        s_split[split]
        s_sample[sample]
        s_materialize[materialize]
        s_reconcile[reconcile]
        s_downsample[downsample]
        s_yolo[create-dataset]
        s_yolotrain[train-yolo]
        s_yolotune[tune-yolo]
        s_supcon[train-supcon]
        s_clf[train-classifier]
        s_two[train-two-stage]
        s_bundle[export-onnx]
        s_ubundle[export-ultralytics]
    end

    subgraph lib["src/smartrodent/"]
        acquisition_configuration["acquisition.configuration"]
        sources["acquisition.sources"]
        acquisition_acquisition["acquisition.acquisition"]
        downloader["acquisition.downloader"]
        filtering["curation.filtering"]
        vlm_filter
        vlm_backends["curation.vlm_backends"]
        splitting["curation.splitting"]
        sampling["curation.sampling"]
        oversampling["curation.oversampling"]
        dataset_splitting
        records["records"]
        materialization["curation.materialization"]
        reconciliation["curation.reconciliation"]
        downsampling["curation.downsampling"]
        cropping_configuration["cropping.configuration"]
        yolo_dataset_creation
        detectors["cropping.detectors"]
        yolo_training
        supcon_training
        classifier_training
        pipelines["pipelines"]
        study["study"]
        onnx_bundle
        ultralytics_bundle
        base["bundle.base"]
        logging_setup
    end

    s_inat --> acquisition_configuration
    s_inat --> logging_setup
    acquisition_configuration --> sources
    acquisition_configuration --> acquisition_acquisition
    acquisition_acquisition --> downloader
    acquisition_acquisition --> sources
    s_filter --> filtering
    filtering --> vlm_filter
    filtering --> records
    vlm_filter --> vlm_backends
    s_split --> splitting
    splitting --> dataset_splitting
    splitting --> records
    s_sample --> sampling
    sampling --> dataset_splitting
    sampling --> oversampling
    s_materialize --> materialization
    s_reconcile --> reconciliation
    s_downsample --> downsampling
    materialization --> records
    reconciliation --> records
    downsampling --> records
    s_yolo --> cropping_configuration
    cropping_configuration --> yolo_dataset_creation
    cropping_configuration --> detectors
    s_yolotrain --> yolo_training
    s_yolotune --> yolo_training
    s_supcon --> supcon_training
    s_supcon --> pipelines
    s_supcon --> study
    s_supcon --> logging_setup
    s_clf --> classifier_training
    s_clf --> pipelines
    s_clf --> study
    s_clf --> logging_setup
    s_two --> pipelines
    s_two --> logging_setup
    s_bundle --> onnx_bundle
    s_ubundle --> ultralytics_bundle
    onnx_bundle --> base
    ultralytics_bundle --> base
```

#### Data acquisition and preparation modules

The VLM filter and the splitters are built with `from_yaml()` by convention
(U6 deleted the `Configurable` protocol that used to declare this); the
acquisition plan, the VLM filter and the dataset-creation plan all read their
settings through `config_loading.load_section`. Settings are validated with
types from `settings`. `acquisition.configuration`, `vlm_filter` and
`cropping.configuration` build their source, backend and detector through
`components.ComponentSpec`, resolving bare names in `acquisition.sources`,
`vlm_backends` and `cropping.detectors` respectively (U3, U4), never in the
module that builds the spec; `acquisition.downloader` and both sources retry
through `http_session`.

```mermaid
flowchart LR
    subgraph data["Data acquisition and preparation"]
        acquisition_configuration["acquisition.configuration"]
        sources["acquisition.sources"]
        acquisition_acquisition["acquisition.acquisition"]
        downloader["acquisition.downloader"]
        vlm_filter
        vlm_backends["curation.vlm_backends"]
        dataset_splitting
        cropping_configuration["cropping.configuration"]
        yolo_dataset_creation
        detectors["cropping.detectors"]
    end

    subgraph foundation["Foundation"]
        config_loading
        components
        http_session
        settings
    end

    acquisition_configuration --> config_loading
    acquisition_configuration --> components
    acquisition_configuration --> settings
    acquisition_configuration --> sources
    acquisition_configuration --> acquisition_acquisition
    acquisition_acquisition --> downloader
    acquisition_acquisition --> sources
    downloader --> http_session
    sources --> http_session
    sources --> settings
    vlm_filter --> components
    vlm_filter --> config_loading
    vlm_filter --> settings
    vlm_filter --> vlm_backends
    vlm_backends --> settings
    dataset_splitting --> config_loading
    dataset_splitting --> settings
    cropping_configuration --> config_loading
    cropping_configuration --> components
    cropping_configuration --> settings
    cropping_configuration --> yolo_dataset_creation
    cropping_configuration --> detectors
    yolo_dataset_creation --> settings
    detectors --> settings
    components --> settings
```

#### Training modules

Almost every training module imports `settings` (settings types
and parsing), and the orchestration and stage modules also import
`config_loading` and `components`. To keep the diagrams readable, those foundation edges are
left out. `configuration` and `pipelines` also import `logging_setup` for
their `logging` section, and `study` (for `reject_search_tags`). `onnx_bundle` (which only
imports `bundle.base` and `transforms`), `ultralytics_bundle` (which only imports
`bundle.base` and `model_card`), `yolo_training` and `eval` stand apart and are in neither
diagram.

The first diagram shows how the training packages depend on each other:

```mermaid
flowchart TB
    pipelines["pipelines"]
    lightning["lightning (next diagram)"]
    study["study: search_space,<br/>configuration, study"]
    mlops["mlops: configuration,<br/>tracking, registry"]
    types["types: TrainingResult,<br/>Objective"]
    core["core: model_card,<br/>output_paths"]

    pipelines --> lightning
    pipelines --> study
    pipelines --> mlops
    pipelines --> core
    lightning --> study
    lightning --> mlops
    lightning --> types
    lightning --> core
    study --> mlops
    study --> types
    mlops --> types
```

The second shows the modules inside `training.lightning`. `configuration`
(ex `stage_configurations`) is the base of lightning (S4): it imports `encoders` but
neither `stage_runner` nor the tasks, which instead import it — the arrows between them
point the other way from the pre-P4 layout.

```mermaid
flowchart TB
    supcon_training --> stage_experiment
    classifier_training --> stage_experiment
    supcon_training --> supcon_task
    classifier_training --> classifier_task
    classifier_training --> datasets
    stage_experiment --> configuration
    stage_experiment --> stage_runner
    stage_experiment --> onnx_export
    onnx_export --> supcon_task
    onnx_export --> classifier_task
    stage_runner --> configuration
    supcon_task --> configuration
    classifier_task --> configuration
    supcon_task --> encoders
    classifier_task --> encoders
    supcon_task --> datasets
    configuration --> encoders
    encoders --> yolo_encoder
```

`settings`, `config_loading`, `datasets`, and `model_card` import
nothing else from the package, so they are the safest places to start reading.

### Class diagrams

Notation: `<|--` inheritance or protocol implementation, `*--` the owner
creates and keeps the part as an attribute, `o--` the owner keeps a part
built elsewhere, and `..>` creates temporarily, uses, or returns. `<<dataclass>>` marks frozen
dataclasses. Only the main public methods are listed. The
`TypedDict` settings schemas in `settings` are omitted.

#### Data acquisition and preparation

The VLM filter and the splitters are built directly with `from_yaml()` (U6
deleted the `Configurable` protocol that used to declare that contract; they
still each define the classmethod by convention). The acquisition plan and
the dataset-creation plan are parsed with `from_yaml()` and then built
(`build()`, `creators()`).

**Acquisition**

```mermaid
classDiagram
    direction TB

    class AcquisitionPlan {
        <<dataclass>>
        +from_yaml(path)$
        +build()
    }
    class ImageAcquisition {
        +retrieve_records()
        +download_images()
        +download()
    }
    class RecordSource {
        <<Protocol>>
        +retrieve(name)
    }
    class InaturalistSource
    class LilaSource
    class ImageDownloader {
        +download(url, path)
        +close()
    }

    AcquisitionPlan ..> ImageAcquisition : builds
    ImageAcquisition o-- RecordSource
    ImageAcquisition o-- ImageDownloader
    RecordSource <|-- InaturalistSource
    RecordSource <|-- LilaSource
```

**Curation**

```mermaid
classDiagram
    direction TB

    class VLMFilter {
        +filter_data(records_by_species)
        +output_columns
    }
    class VLMBackend {
        <<Protocol>>
        +generate(image_paths, system_prompt, prompt, schema)
        +close()
    }
    class OllamaBackend
    class VllmBackend
    class DatasetSplitter {
        +split(frame)
    }
    class TrainingDatasetSampler {
        +sample(frame)
    }

    VLMFilter o-- VLMBackend
    VLMBackend <|-- OllamaBackend
    VLMBackend <|-- VllmBackend
```

**Cropping**

```mermaid
classDiagram
    direction TB

    class DatasetCreationPlan {
        +creators()
        +create()
    }
    class YoloDatasetCreator {
        +create()
    }
    class Detector {
        <<Protocol>>
        +detect(image_paths)
    }
    class SpeciesNetDetector
    class DatasetLayout {
        <<Protocol>>
        +create_directories(root, class_names)
        +write(root, species, class_index, row, stem, detections)
        +training_paths()
    }
    class DetectorLayout
    class ClassifierLayout

    DatasetCreationPlan ..> YoloDatasetCreator : builds
    YoloDatasetCreator o-- Detector
    YoloDatasetCreator o-- DatasetLayout
    Detector <|-- SpeciesNetDetector
    DatasetLayout <|-- DetectorLayout
    DatasetLayout <|-- ClassifierLayout
```

#### Single-stage experiments: SupCon and CE classifier

Each experiment is built from a frozen configuration dataclass and returns a
`TrainingResult`. Both stages train a Lightning module (`SupConTask`,
`ClassifierTask`) around a plain PyTorch encoder through one `StageRunner`;
`StageExperiment` owns tracking, export, model cards and publication.

**Configuration and run**

```mermaid
classDiagram
    direction LR

    class StageConfiguration {
        <<dataclass>>
        +from_yaml(path)$
        +from_mapping(values)$
        +artifacts
        +to_dict()
    }
    class SupConConfiguration {
        <<dataclass>>
    }
    class ClassifierConfiguration {
        <<dataclass>>
        +head
        +metric_definition
    }
    class MlflowConfiguration {
        <<dataclass>>
    }
    class StageExperiment {
        <<abstract>>
        +run()
        +run_with_result(epoch_callback)
        +promote(configuration, result)$
        +protected()$
        +configure(document, directory)$
        +train(configuration, epoch_callback)$
    }
    class SupConExperiment
    class ClassifierExperiment
    class StageRunner {
        +fit(task, train_loader, ...)
    }
    class OnnxExporter {
        +classifier(checkpoint)
        +encoder(checkpoint)
    }
    class Tracking {
        +start_run()
        +log_best_artifacts()
    }
    class ModelRegistry {
        +register(run_id, ...)
        +promote(result)
    }
    class TrainingResult {
        <<dataclass>>
        +best_checkpoint
        +best_value
        +to_dict()
    }

    StageConfiguration <|-- SupConConfiguration
    StageConfiguration <|-- ClassifierConfiguration
    StageConfiguration o-- MlflowConfiguration
    StageExperiment <|-- SupConExperiment
    StageExperiment <|-- ClassifierExperiment
    StageExperiment *-- StageRunner
    StageExperiment *-- OnnxExporter
    StageExperiment ..> Tracking
    StageExperiment ..> ModelRegistry
    StageExperiment ..> TrainingResult
    SupConExperiment o-- SupConConfiguration
    ClassifierExperiment o-- ClassifierConfiguration
```

**Tasks, data and encoder**

```mermaid
classDiagram
    direction LR

    class SupConExperiment
    class ClassifierExperiment
    class SupConTask {
        <<LightningModule>>
    }
    class ClassifierTask {
        <<LightningModule>>
        +native_model()
    }
    class SupConData
    class ImageDataset
    class ImageTransforms
    class Encoder {
        <<Protocol>>
        +feature_dim
        +forward(images)
        +reinitialize_post_pooling() optional
        +to_native(head, labels) optional
    }
    class YoloEncoder
    class FreezePolicy
    class Reinitialization
    class OnnxExporter {
        +classifier(checkpoint)
        +encoder(checkpoint)
    }

    SupConExperiment *-- SupConTask
    SupConExperiment *-- SupConData
    ClassifierExperiment *-- ClassifierTask
    ClassifierExperiment *-- ImageDataset
    SupConData *-- ImageTransforms
    SupConTask *-- Encoder
    ClassifierTask *-- Encoder
    SupConTask o-- FreezePolicy
    ClassifierTask o-- FreezePolicy
    ClassifierTask o-- Reinitialization
    Encoder <|.. YoloEncoder
    OnnxExporter ..> SupConTask : exports encoder
    OnnxExporter ..> ClassifierTask : exports probabilities
```

#### Hyperparameter studies and two-stage training

Optuna studies sample a `SearchSpace` built from `!suggest-float`,
`!suggest-int`, and `!suggest-categorical` tags; `!coupled` values follow a
categorical choice. One `Study` (`smartrodent.training.study`) drives any
stage through the `Trainable` protocol (`protected()`, `configure(document,
directory)`, `train(configuration, epoch_callback)`); `SupConExperiment` and
`ClassifierExperiment` satisfy it through classmethods inherited from
`StageExperiment`, so `Study` imports neither (D16). `TwoStagePlan` validates
every stage candidate of a `TwoStageConfiguration`, and `run_two_stage`
(`smartrodent.training.pipelines`, a function, not a class, D16) chains a
SupCon stage (one run or a study) into a classifier stage (one run or a
study) through the selected encoder checkpoint.

**The study**

```mermaid
classDiagram
    direction TB

    class Study {
        +from_document(trainable, document)$
        +from_yaml(trainable, path)$
        +preflight()
        +run() StudyResult
    }
    class Trainable {
        <<Protocol>>
        +protected()
        +configure(document, directory)
        +train(configuration, epoch_callback)
    }
    class SearchSpace {
        +from_document(...)$
        +sample(trial)
        +decode(params)
        +resolve(params)
    }
    class StudyConfiguration {
        <<dataclass>>
        +build_sampler()
        +build_pruner()
    }
    class ComponentSpec {
        <<dataclass>>
        +build(namespace, base)
    }
    class Objective {
        <<dataclass>>
        +check(result, split)
        +select_best(results)
    }
    class StudyResult {
        <<dataclass>>
    }
    class StageExperiment {
        +protected()$
        +configure(document, directory)$
        +train(configuration, epoch_callback)$
    }
    class SupConExperiment
    class ClassifierExperiment
    class TrainingResult

    Study *-- StudyConfiguration
    Study *-- SearchSpace
    Study *-- Objective
    Study o-- Trainable
    Study ..> StudyResult
    StageExperiment <|-- SupConExperiment
    StageExperiment <|-- ClassifierExperiment
    Trainable <|.. StageExperiment : classmethods
    StudyConfiguration *-- ComponentSpec
    StudyResult o-- TrainingResult
```

**The two-stage pipeline**

```mermaid
classDiagram
    direction LR

    class TwoStageConfiguration {
        <<dataclass>>
        +from_yaml(path)$
        +study(stage)
    }
    class StageStudies {
        <<dataclass>>
    }
    class TwoStagePlan {
        +classifier_run(checkpoint)
        +classifier_study(checkpoint, key)
    }
    class run_two_stage {
        <<function>>
    }
    class TwoStageResult {
        <<dataclass>>
    }
    class SupConConfiguration
    class ClassifierConfiguration
    class Study {
        +from_document(trainable, document)$
        +from_yaml(trainable, path)$
        +preflight()
        +run() StudyResult
    }
    class SupConExperiment
    class ClassifierExperiment
    class TrainingResult

    TwoStageConfiguration *-- StageStudies
    TwoStagePlan o-- TwoStageConfiguration
    TwoStagePlan *-- SupConConfiguration
    TwoStagePlan *-- ClassifierConfiguration
    TwoStagePlan *-- Study
    run_two_stage ..> TwoStagePlan
    run_two_stage ..> SupConExperiment
    run_two_stage ..> ClassifierExperiment
    run_two_stage ..> TwoStageResult
    TwoStageResult o-- TrainingResult
```

#### Ultralytics trainer and representation evaluation

These classes stand apart from the experiment framework above.
`UltralyticsTrainer` wraps Ultralytics detector or classifier training, tuning,
and export. The `eval` classes extract features from a fixed image subset and
compare them with t-SNE (see
[`notebooks/`](notebooks/)).

```mermaid
classDiagram
    direction LR

    class UltralyticsTrainer {
        +from_yaml(config_path)$
        +train() DataFrame
        +tune() Path
        +export() str
    }
    class UltralyticsSettings {
        <<dataclass>>
        +task
        +train_kwargs
        +tune_kwargs
        +export_kwargs
    }
    class UltralyticsTask {
        <<protocol>>
        +data_argument(dataset)
        +epoch_metrics(trainer)
    }
    class DetectTask
    class ClassifyTask
    class PerClassMetricsRecorder {
        +\_\_call\_\_(trainer)
        +frame()
    }
    class MlflowTrackingConfiguration {
        <<dataclass>>
        +configure(operation)
    }

    class Dataset {
        <<PyTorch>>
    }
    class EvaluationImages
    class FeatureExtractor {
        +extract(dataset) EvaluationFeatures
    }
    class EvaluationFeatures {
        <<dataclass>>
        +pooled
        +projected
        +labels
    }
    class TsneComparison {
        +project(features)
        +plot(...)
    }

    UltralyticsTrainer *-- UltralyticsSettings
    UltralyticsTrainer o-- UltralyticsTask
    UltralyticsTrainer ..> PerClassMetricsRecorder : registers
    UltralyticsSettings o-- MlflowTrackingConfiguration
    UltralyticsTask <|.. DetectTask
    UltralyticsTask <|.. ClassifyTask
    Dataset <|-- EvaluationImages
    FeatureExtractor ..> EvaluationImages : reads
    FeatureExtractor ..> EvaluationFeatures : produces
    TsneComparison ..> EvaluationFeatures : projects
```

## CLI reference

### Invocation and arguments

`smartrodent` is one `click` command group (`smartrodent/cli.py`, U6), installed as the
`smartrodent` console script. Every subcommand below takes **one required positional YAML
path**, plus `--help`:

```text
smartrodent <command> [OPTIONS] CONFIG
```

There is no `--config` flag or general command-line parameter-override interface. Set
experiment parameters in YAML. Each command imports its own stem only once it runs, so
running one command never loads another command's dependencies (S1).

For help without starting a workflow:

```bash
smartrodent train-supcon --help
smartrodent train-classifier --help
smartrodent train-two-stage --help
```

Configuration paths and directory/weight paths inside configs are interpreted
relative to the **working directory**, not the YAML file's directory. The
examples assume the repository root. Metadata CSV image references follow a
different convention described under [portable dataset paths](#portable-dataset-paths).

### Acquisition and data preparation

For each row, invoke `smartrodent <command> configs/<configuration>`.
These commands download, infer, or write dataset artifacts; they are not
validation-only commands.

| Command | Configuration(s) under `configs/` | Input, operation, and output |
| --- | --- | --- |
| `download` | [`data_config_full.yaml`](configs/data_config_full.yaml), [`dataset_config_srilanka.yaml`](configs/dataset_config_srilanka.yaml), [`data_config_lila.yaml`](configs/data_config_lila.yaml) | Builds an `AcquisitionPlan`; the configured `source` (`InaturalistSource` or `LilaSource`, D11) selects observations and downloads per-name `records.csv` and `imgs/` into `output_path`. |
| `filter` | [`filter_data_vlm_config_animal.yaml`](configs/filter_data_vlm_config_animal.yaml), [`filter_data_vlm_config_birds.yaml`](configs/filter_data_vlm_config_birds.yaml), [`filter_data_vlm_config_snakes.yaml`](configs/filter_data_vlm_config_snakes.yaml), [`filter_data_vlm_config_thermal.yaml`](configs/filter_data_vlm_config_thermal.yaml) | Reads species CSVs and source images; runs the selected Ollama/vLLM backend and writes task-labelled CSVs under `paths.output_root`. |
| `materialize` | [`materialize_filtered_data.yaml`](configs/materialize_filtered_data.yaml) | Partitions records by rejection flags; writes `kept/` and `rejected/` metadata and relative image symlinks for review. |
| `reconcile` | [`reconcile_filtered_data.yaml`](configs/reconcile_filtered_data.yaml) | Reads original metadata and an already prepared human-corrected image tree; validates associations and writes `records_corrected.csv`. Does not perform the human review itself. |
| `split` | [`dataset_splitter.yaml`](configs/dataset_splitter.yaml) | Discovers per-species CSVs using `paths.records_glob`; assigns train/validation/test rows and writes per-species split metadata. |
| `sample` | [`training_dataset_sampler.yaml`](configs/training_dataset_sampler.yaml) | Oversamples training rows using the configured rule (`smartrodent.curation.oversampling:compute_oversampling` by default); preserves non-training splits and saves metadata plus config/rule-source snapshots. |
| `downsample` | [`downsample_dataset.yaml`](configs/downsample_dataset.yaml) | Alternative metadata operation: caps each species CSV at `max_images_per_class` using `rng_seed`; does not copy images. Not a declared DVC stage. |
| `create-dataset` | [`create_yolo_detector_dataset.yaml`](configs/create_yolo_detector_dataset.yaml), [`create_yolo_classifier_dataset.yaml`](configs/create_yolo_classifier_dataset.yaml) | Builds the configured `creator` once per `datasets` entry; runs SpeciesNet to write detector labels/source symlinks or classifier image crops into new destinations. |

Examples—choose the relevant command, rather than executing this block as an
unattended pipeline:

```bash
smartrodent download configs/data_config_full.yaml
smartrodent download configs/data_config_lila.yaml
smartrodent filter configs/filter_data_vlm_config_animal.yaml
smartrodent materialize configs/materialize_filtered_data.yaml
smartrodent reconcile configs/reconcile_filtered_data.yaml
smartrodent split configs/dataset_splitter.yaml
smartrodent sample configs/training_dataset_sampler.yaml
smartrodent downsample configs/downsample_dataset.yaml
smartrodent create-dataset configs/create_yolo_classifier_dataset.yaml
```

### Training and tuning

These commands initialize models and start actual training. They do not expose
`--dry-run`, `--validate-only`, `--resume`, `--epochs`, or `--device` options.

| Command | Workflow and reported output |
| --- | --- |
| `smartrodent train-supcon configs/train_supcon_config.yaml` | One fresh standalone SupCon run, or an Optuna study; prints each final `last.ckpt` path and, for a study, the selected `best.ckpt`. |
| `smartrodent train-classifier configs/train_classifier_config.yaml` | One fresh standalone CE classifier run, or an Optuna study; prints final checkpoints and, for a study, the selected `best.ckpt`. |
| `smartrodent train-two-stage configs/train_two_stage_config.yaml` | SupCon run or study, encoder selection, then CE run or study; prints final classifier checkpoints and the selected classifier's `best.ckpt`. |
| `smartrodent train-yolo configs/train_yolo_detector_config.yaml` (or `train_yolo_classifier_config.yaml`) | Ultralytics training of the configured `task`, then the configured export; prints the export location. |
| `smartrodent tune-yolo configs/train_yolo_classifier_config.yaml` | Ultralytics `YOLO.tune` with the config's `tune_kwargs`; prints the tuning project directory. Never exports: the best weights and `best_hyperparameters.yaml` stay in the tuner's `<name or tune>[N]/` subdirectory of it (numbered on reruns). |

`train-supcon` and `train-classifier` run an Optuna study instead of the
single configured run when the configuration has a top-level `tuning` section;
without it, search tags are rejected. In
`train-two-stage`, the root `tuning` section chooses the stages that run as
studies. See [Hyperparameter studies with Optuna](#hyperparameter-studies-with-optuna).

The two Ultralytics commands are separate from the modern SupCon/CE experiment
implementation. Each copies its config into the training or tuning project
directory before it runs; the device comes from `device` in the config.

### Exporting a registered classifier

| Command | Workflow and reported output |
| --- | --- |
| `smartrodent export-onnx configs/export_onnx_bundle_srilanka.yaml` (or `export_onnx_bundle_inaturalist.yaml`) | Reads the registered CE classifier from MLflow (no training) and writes a new bundle directory for `sentinel-rat-ml-pipeline`; prints `Bundle written: <output_directory>`. Details under [Sharing ONNX exports](#sharing-onnx-exports). |
| `smartrodent export-ultralytics configs/export_ultralytics_bundle.yaml` | Exports an Ultralytics classifier or detector `best.pt` to ONNX (no training) and writes a new bundle directory; prints `Bundle written: <output_directory>`. Details under [Bundles from Ultralytics checkpoints](#bundles-from-ultralytics-checkpoints). |

## Configuration guide

The three modern training examples contain inline comments listing node
choices, types, and ranges:

- [`train_supcon_config.yaml`](configs/train_supcon_config.yaml): standalone SupCon.
- [`train_classifier_config.yaml`](configs/train_classifier_config.yaml): standalone CE, as a grid study over head settings.
- [`train_two_stage_config.yaml`](configs/train_two_stage_config.yaml): unified two-stage experiment.

These are different schemas from the standalone Ultralytics configs
[`train_yolo_detector_config.yaml`](configs/train_yolo_detector_config.yaml) and
[`train_yolo_classifier_config.yaml`](configs/train_yolo_classifier_config.yaml),
which use `task`, `train_kwargs`, `tune_kwargs`, and `export_kwargs`.

### Configuration families

| Family | Main structure/options |
| --- | --- |
| iNaturalist | `output_path`, `names` (species), `max_retries`/`backoff_factor` (image downloads), and `source: {name: InaturalistSource, parameters}`: years or year range, observation/license filters, caps, cache/API-retry settings (D11). |
| LILA | `output_path`, `names` (classes), `max_retries`/`backoff_factor` (image downloads), and `source: {name: LilaSource, parameters}`: index/taxonomy URLs, dataset-to-license mapping, allowed licenses, `classes` (must match `names`; needed to rank ambiguous labels), cap, seed (D11). |
| VLM filters | Input/output `paths`, optional `species`, and a `filter` section: `taskname`, `answer_schema` (its `label` enum defines the labels), prompts that cite it as `{answer_schema}`, column names, and `backend: {name, parameters}` (`OllamaBackend` or `VllmBackend`, whose `engine`/`sampling` pass through to vLLM). |
| Review materialization/reconciliation | Input/output paths, rejection-column prefix or corrected partition/column lists, accepted image suffixes. |
| Splitting/sampling/downsampling | Input/output metadata roots, record discovery, split/sampling rules, seeds, or per-class caps. |
| YOLO dataset creators | `detector: {name, parameters}` (`SpeciesNetDetector` or `module:Class`), `layout` (`detector` or `classifier`), `class_names`, `batch_size`, and a `datasets` list of `path_to_image_data`/`dataset_output_path` pairs. |
| Modern standalone training | Top-level data/output, transforms, validation, tracking, `encoder`, and the `optimizer`, `scheduler`, `early_stopping` and `trainer` sections shared by both stages, plus an optional `logging: {suppress: [regex, ...]}` for console output; CE adds `head`, `freeze`, `reinitialization` and `native_checkpoint`. |
| Two-stage training | Root `output_directory`, shared `data`, `supcon`, `classifier`, optional shared `mlflow`, optional per-stage `tuning`, and an optional root-level `logging` section (stage sections must not contain their own). |
| Optuna studies | A standalone SupCon or CE configuration with `!suggest-*` tags plus a top-level `tuning` section; see [Hyperparameter studies with Optuna](#hyperparameter-studies-with-optuna). |
| Ultralytics trainer | `task` (`detect`/`classify`), `model`, `dataset`, native `train_kwargs`/`export_kwargs`, optional `tune_kwargs` (`iterations`, `space`, real overrides), and optional wrapper-specific `mlflow` settings. |
| Model cards | [`model_card_template.yaml`](configs/model_card_template.yaml): model, classes, validation, provenance, and editable narrative. |
| ONNX bundle export | [`export_onnx_bundle_inaturalist.yaml`](configs/export_onnx_bundle_inaturalist.yaml), [`export_onnx_bundle_srilanka.yaml`](configs/export_onnx_bundle_srilanka.yaml): `tracking_uri`, `registered_model_name`, `alias` (default `champion`; ignored when `version` is set), optional `version`, `output_directory`, and `taxonomy` (label to `Taxon` fields). Parsed into `OnnxBundleConfiguration` (U5), then passed to `OnnxBundleExporter`. |
| Ultralytics bundle export | [`export_ultralytics_bundle.yaml`](configs/export_ultralytics_bundle.yaml): `checkpoint`, `model_card_template`, `output_directory`, `info` (`name`, `version`, `description`), `taxonomy` (classifiers only), and `confidence` (detectors only). Parsed into `UltralyticsBundleConfiguration` (U5), then passed to `UltralyticsBundleExporter`. Card templates: [`model_card_template_ultralytics_classifier.yaml`](configs/model_card_template_ultralytics_classifier.yaml), [`model_card_template_ultralytics_detector.yaml`](configs/model_card_template_ultralytics_detector.yaml). |

### Search tags and coupled values

The training CLIs load configurations with `smartrodent.core.config.loading`, which
knows the study tags `!suggest-float`, `!suggest-int`, `!suggest-categorical`
and `!coupled`; plain `yaml.safe_load()` does not accept them. Tags require a
`tuning` section (in a two-stage document: `tuning.<stage>`); a configuration
without one is a single run, and a tag in it is an error.

A grid is a study over `!suggest-categorical` choices with
`sampler: {name: BruteForceSampler}`, which trains every combination once and
then stops. `!coupled` pairs values with a categorical's choices by position,
without adding an independent dimension:

```yaml
# Fragment within a standalone classifier configuration:
head: !suggest-categorical
  choices: [linear, full]
freeze:
  prefixes: !coupled
    target: head
    values: [[network], [network.model.0, network.model.1]]
  batchnorm: eval
```

This fragment describes two head combinations. Coupled lists have the same
length as their target's choices, and targets are full dotted paths from the
document root. In a two-stage document, the corresponding target is
`classifier.head`. Choices can be any YAML value,
including lists and mappings; Optuna stores the choice index, and reports show
the value. The stages of the two-stage workflow are searched independently;
classifier choices do not multiply SupCon training runs. See
[Hyperparameter studies with Optuna](#hyperparameter-studies-with-optuna).

### Shared modern training options

| Node | Choices/meaning |
| --- | --- |
| `transforms` | torchvision v2 keyword dictionaries; `image_size` is a positive square size. Augmentation `p` values range from 0 to 1. |
| `encoder` | `{name, parameters}` of an encoder class or factory (`YoloEncoder`, or `module:attr`); in CE also `{checkpoint: path}` of a SupCon or classifier `.ckpt`. In the two-stage pipeline the classifier's `encoder` is reserved: the winning SupCon `best.ckpt` is supplied. |
| `optimizer` | `{name, parameters}` of a `torch.optim` optimizer, e.g. `AdamW` with `lr`. |
| `scheduler` | A list of phases `{name, parameters, epochs?, interval?}`. `[]` keeps the learning rate constant; several phases run in sequence (all but the last set `epochs`); `ReduceLROnPlateau` must be alone and follows the stage's objective; `interval: step` is allowed for a single phase. |
| `early_stopping` | `null`, or native Lightning `EarlyStopping` options such as `patience` and `min_delta`; the monitored metric and direction come from the stage's objective. |
| `trainer` | Native `lightning.Trainer` arguments (`accelerator`, `devices`, `precision`, ...; the sample configs set `num_sanity_val_steps: 0` to skip scoring before the first epoch). `max_epochs` is required; `callbacks`, `logger` and `default_root_dir` belong to the runner and are rejected. |
| `freeze` | `{prefixes: [...], batchnorm: eval \| adapt}`: encoder parameter-name prefixes to freeze, on dotted boundaries (`network.model.1` does not match `network.model.10`); an unmatched prefix fails before training. `eval` keeps frozen BatchNorm statistics fixed, `adapt` updates them. For `YoloEncoder`, layer `N` is `network.model.N` and `network` is the whole encoder. |
| CE `head` | `linear` (default) puts a new final layer on the encoder's features. `full` also renews everything after the pooling through the encoder's optional `reinitialize_post_pooling()`; for YOLO that is the `Classify` convolution. An encoder without the method rejects `full` before training. The head is always newly initialized. |
| CE `reinitialization` | Optional `{prefixes, source: random}`: the matched encoder modules redraw themselves; every other parameter stays intact. |
| CE `native_checkpoint` | `true` also writes an Ultralytics `best.pt` next to `best.ckpt` (needs an encoder with `to_native`, such as `YoloEncoder`); `YOLO(path)` loads it. Rejected before training for other encoders. |
| `workers`, `seed` | Nonnegative loader worker count and integer seed in `[0, 2**32)`. The device is set by `trainer.accelerator`. |
| `validation_dataset` | Existing class-folder validation split, or `null` for standalone training-only operation. Two-stage selection uses validation. |
| CE `validation_metrics` | Named sklearn scorers `{alias: {name, parameters}}`, or `null`. Each receives true/predicted labels, not probabilities. |
| CE `tracked_metric`, `tracked_mode` | `ce_loss_mean` (default) or a `validation_metrics` alias; `tracked_mode` is `min`, `max`, or omitted for loss-min/score-max. SupCon always minimizes `supcon_loss_mean`. |
| `mlflow` | `null`/omitted, or tracking/registry settings described below. |
| `model_card_template` | Optional template path; defaults to `configs/model_card_template.yaml`. |
| `onnx_export` | `null`/omitted for no export, or a mapping with optional `dynamic` (default `false`: batch 1 at `image_size`; `true`: any batch and image size) and `simplify` (default `true`: onnxslim). `{}` exports with these defaults. The opset is not configurable; see [Sharing ONNX exports](#sharing-onnx-exports). |
| `logging` | Optional `{suppress: [regex, ...]}`. A console message in which any pattern is found (`re.search`) is hidden on the console but kept in `training.log`. Invalid patterns fail when the configuration loads. In the two-stage pipeline the section is root-level only. |

SupCon logs `supcon_loss_min`, `supcon_loss_mean`, `supcon_loss_std` and
`supcon_loss_max`; the mean selects the best checkpoint and drives early stopping
(without validation, the training mean does). CE logs `ce_loss_mean`, the
unweighted full-split mean cross-entropy, and the configured sklearn aliases;
these names are reserved. With validation, the epoch's training statistics are
logged in the same hook as `train_supcon_loss_*` (min, mean, std, max) and
`train_ce_loss_mean`, so `metrics.csv` gets one complete row per epoch. An epoch
in which validation does not run (for example through Lightning's
`check_val_every_n_epoch`) logs no training mean. Ties go to the earliest epoch. A nonfinite loss raises
`FloatingPointError` before anything is published.

Use `min` for losses and `max` for scores where larger is better. Without CE
validation, only `ce_loss_mean` on the training split can be tracked and no
champion is selected; a study ranks trials by the configured objective and
requires validation.

Both stages train in the precision set by `trainer.precision` and start fresh
optimizer state. The commands do not expose training resumption.

### Inspect configuration without training

There is no validation-only CLI flag, but the library configuration loaders
validate settings without constructing models or starting runs:

```python
from smartrodent.training.lightning.configuration import SupConConfiguration
from smartrodent.training.pipelines.configuration import TwoStageConfiguration
from smartrodent.training.pipelines.pipelines import TwoStagePlan

supcon = SupConConfiguration.from_yaml("configs/train_supcon_config.yaml")
pipeline = TwoStageConfiguration.from_yaml("configs/train_two_stage_config.yaml")
plan = TwoStagePlan(
    pipeline
)  # validates every candidate, builds encoders and reads card templates; trains nothing
print(len(plan.supcon_configurations), len(plan.classifier_candidates))
```

`ClassifierConfiguration.from_yaml(path)` (from `smartrodent.training.lightning.configuration`) does the same for a single classifier
run.

Study configurations prevalidate the same way: `Study.from_yaml(SupConExperiment, path)` and
`Study.from_yaml(ClassifierExperiment, path)` (the experiment classes from
`smartrodent.training.lightning.supcon_training`/`classifier_training`, `Study`
from `smartrodent.training.study.study`) parse the
`tuning` section and search space and build every prevalidated candidate. They
do not open the Optuna storage or start trials. `is_study_configuration(path)`
reports whether a file has a `tuning` section.

Parsing is not a complete encoder/device compatibility check. Creating an
experiment additionally prepares datasets, transforms, scorers, templates and the
task (encoder, freeze, head and reinitialization checks).

## Dataset workflow

### Acquisition and filtering

The iNaturalist downloader builds an `AcquisitionPlan` naming `InaturalistSource`
and stores one species folder with `records.csv` and `imgs/` per configured
name. Choose species (`names`), observation years, quality grade, allowed
licenses, and download caps in its config. Configurations are copied into
outputs for provenance (`snapshot_config`, A2), and the command logs to the
console and to `inaturalist_dataset.log` in the output folder. A permanently
missing image (404/410) is skipped and logged rather than failing the run (B5);
a run killed mid-download cannot leave a truncated file a later run accepts,
since images are written atomically (B7).

LILA uses dataset-level licenses and a taxonomy mapping to match configured
Latin taxa or raw labels such as `empty` and `vehicle`. Its image cap is per
class **and per LILA dataset**. Sequence-aware sampling uses the configured seed;
metadata is cached under the LILA output, and the command logs to
`lila_dataset.log` there. LILA has its own DVC download stage but
is not automatically merged into the iNaturalist filtering branch. Both
downloaders share the same `ImageAcquisition`/`ImageDownloader` behind
`AcquisitionPlan`; only the configured `source` (`InaturalistSource` or
`LilaSource`) differs.

The animal, flying-bird, and snake VLM filters annotate metadata in sequence.
The thermal-filter config is an additional direct-command workflow, not a stage
in the current DVC graph. Backend selection, prompts, model names, batching, and
input/output paths come from each filter config. The answer schema is written once
in the config: the backend enforces it and the prompt cites it. Each label gets a
boolean column `<label>_<taskname>` (e.g. `kept_animal`); every other answer, such
as `needs_human_review`, is saved as `vlm_<taskname>_<field>`. Species outside a
config's `species` list pass through with `False` labels and empty answers.

Materialization exposes kept/rejected images through symlinks. Human review is
a separate step: prepare the corrected partition tree expected by the
reconciliation config, then reconcile it against the original records.
Reconciliation does not manufacture decisions or initialize that corrected tree.
Splitting consumes corrected metadata; oversampling operates on training rows
rather than resampling validation/test data. Keep held-out test data out of model
selection and champion comparisons.

### Portable dataset paths

Keep original image roots and stage directories as direct children of one
shared dataset root, normally `datasets/`. CSV `image_path` values are relative
to that root, for example `inaturalist/Mus musculus/imgs/123_0.jpg`, **not** to
the CSV or working directory.

Materialized review images and YOLO detector images use symlinks whose targets
are relative to each link's directory. Moving/copying the whole dataset tree
while preserving symlinks preserves those references; relocating one stage or
rearranging the internal tree does not. Update configured input/output paths
when relocating the tree.

Legacy absolute image references remain readable. Existing CSVs and symlinks
are not automatically converted, and there is no path-prefix migration utility.

### YOLO dataset creation and label order

A `YoloDatasetCreator` combines an input root's split records
(`load_split_records`, with optional `class_names`; `null` discovers species), a
detector (`SpeciesNetDetector` with its inference options) and a layout. The
`classifier` layout writes animal crops; the `detector` layout writes labels and
links to source images. Both preserve existing split assignments and oversampled
rows and require a new destination directory. One detector serves every dataset of
a configuration; its weights load lazily when inference is first needed, not
during configuration loading. `SpeciesNetDetector`'s `pad_width`/`pad_height`
(default `0.0`) grow each detected box by that fraction of its own size, split
evenly around its center and shifted inward at an image edge rather than
exceeding it — the `classifier` layout crops the padded box, and the
`detector` layout writes it as the label's ground-truth box. Useful for
experimenting with how much background a classifier sees.

```python
from smartrodent.cropping.configuration import DatasetCreationPlan

plan = DatasetCreationPlan.from_yaml("configs/create_yolo_classifier_dataset.yaml")
creators = plan.creators()  # reads and checks every dataset's records
# Explicitly writes dataset outputs and may download/load SpeciesNet weights:
# plan.create()
```

Ultralytics classification derives IDs from **alphabetically sorted species
folders under `train/`**, not `data.yaml`'s `names` order. Its classification
wrapper uses a YAML's `path` to locate the dataset. Detection instead uses the
class mapping in `data.yaml`. The modern image datasets also assign alphabetical
IDs for a supplied species list and reuse the established mapping in validation.
Interpret predictions using the model/checkpoint mapping, not the order in an
arbitrary input list.

## Training workflows

### Standalone SupCon

```bash
smartrodent train-supcon configs/train_supcon_config.yaml
```

`classes_per_batch` (P) selects distinct classes and `samples_per_class` (M)
selects source images per class: a batch contains P*M source selections and
2*P*M independently augmented views. `samples_per_epoch` counts source
selections and rounds down to complete batches. `dropout` and `output_features`
configure the projection head; `temperature` controls SupCon loss, and `freeze`
selects encoder parameter prefixes to freeze.

Validation uses a fixed seeded P-K cohort with deterministic single-view
preprocessing and complete batches. Its loss statistics summarize validation
batches, not an exhaustive CE-style traversal of every image. SupCon optimizes
contrastive representations, not a CE classification objective; optional
classification metrics are diagnostics from the classifier outputs.

A single run writes directly to `output_directory`; a study writes one
`trial_NNNN` directory per trial and keeps the temperature fixed across trials.

### Standalone CE classifier

```bash
smartrodent train-classifier configs/train_classifier_config.yaml
```

The encoder is either configured (`encoder: {name, parameters}`, e.g.
`YoloEncoder` with a local `model_name`) or restored from a checkpoint
(`encoder: {checkpoint: runs/supcon/best.ckpt}`), which rebuilds it from the
saved hyperparameters and weights. The encoder is a plain PyTorch module that
returns `(B, feature_dim)` features for RGB in `[0, 1]`; custom encoders follow
the same interface and need no YOLO code. The head is always newly initialized:
`head: linear` adds a new final `Linear`; `head: full` also renews the encoder's
post-pooling part through its optional `reinitialize_post_pooling()` (for
`YoloEncoder`, the `Classify` convolution), keeping everything before it from the
encoder. Which parameters train is decided separately by `freeze`.

`freeze` takes encoder parameter-name prefixes, matched on dotted boundaries, and
fails before training if a prefix matches nothing (in the two-stage pipeline,
before SupCon trains, against every candidate encoder). Frozen modules stay in
eval mode, including Dropout; `batchnorm: eval` fixes the running statistics of
frozen BatchNorm layers, `adapt` updates only those. For `YoloEncoder`, layer `N`
is `network.model.N`. `reinitialization` redraws the modules under further
prefixes randomly before freezing.

Configured torchvision augmentations remain the actual training transforms;
validation uses deterministic, unaugmented preprocessing.

CE uses ordinary shuffled, single-view batches and retains the final partial
batch. Validation traverses the full split, computes sample-weighted mean CE,
and evaluates configured label metrics. Each run owns a fresh model and
optimizer. Without validation, standalone training is allowed and the model is
still registered, but no champion is selected or replaced; a study ranks trials by
the configured objective and requires validation.

A single run uses the output root; a study writes one `trial_NNNN` directory per
trial and a `study.yaml` report. Each run writes `best.ckpt`, `last.ckpt`,
`metrics.csv` and `hparams.yaml`, plus `best.pt` with `native_checkpoint: true`.

### Two-stage SupCon → CE

```bash
smartrodent train-two-stage configs/train_two_stage_config.yaml
```

The root owns shared data, output root, and MLflow settings. `supcon` and
`classifier` contain their respective stage settings rather than copies of the
shared paths/classes. Two-stage orchestration owns the classifier's `encoder`: the key is reserved and
filled with the selected SupCon `best.ckpt`.

Execution:

1. Validate both stages (`TwoStagePlan`): every SupCon candidate, every
   classifier candidate against a placeholder encoder, output paths (including the
   root `config.yaml` and `selection.yaml`), freeze, reinitialization, head and
   native-export settings against every SupCon candidate's encoder, and card
   templates.
2. Train the SupCon run, or every trial of its study. Selection uses the
   configured validation metric and direction; a study keeps the scorer
   definition/options and temperature fixed across trials.
3. Select the winning **best-epoch** checkpoint (`best.ckpt`), not its final `last.ckpt`.
4. Bind that selected encoder/checksum/provenance to the classifier run, or to
   every trial of its study, with fresh model/optimizer state per run.
5. Select the CE winner and, if registration is enabled, compare it with the
   historical champion only after every trial finishes publishing.

The two stages are not a cross-stage Cartesian product. With S SupCon trials and
C classifier trials, execution trains S SupCon models and C classifiers, not
S*C classifiers. Stage failures propagate rather than being skipped. Two-stage
selection uses existing validation data, never a test split. See
[Studies in the two-stage pipeline](#studies-in-the-two-stage-pipeline).

### Ultralytics trainer

`train-yolo` and `tune-yolo` delegate to Ultralytics through
`smartrodent.training.ultralytics.yolo_training`. One config describes one setup:

- `task: detect | classify` selects the dataset layout (`<dataset>/data.yaml` or
  `<dataset>/train`) and the per-class metrics.
- `train_kwargs` and `export_kwargs` are native Ultralytics arguments, passed
  under their own names. `project` and `optimizer` are required in
  `train_kwargs`, `format` in `export_kwargs`; `opset` is rejected, so
  Ultralytics exports with its own best ONNX opset. `data`, `model` and `task`
  are top-level settings and must not appear in the kwargs.
- `tune_kwargs` hold `iterations`, `space` (`name: [low, high]` or
  `[low, high, gain]`) and only the arguments that differ from `train_kwargs`;
  repeating a train value is an error. A `project` override gives the tuning
  its own directory.
- Argument names and types are validated at load time with Ultralytics' own
  checks, so a typo fails before any training starts.

Outputs follow native `project`/`name` settings, not the modern experiment
directory convention. A relative `project` is resolved against the working
directory (the repo root under DVC), not Ultralytics' own `runs` directory, so
it matches the DVC `outs`. The tuner writes into `<project>/<name or tune>`,
numbered (`<name>2`, ...) when that exists. Training also writes `per_class_metrics.csv`
(precision, recall, F1 and support per class and epoch, plus `macro_f1`) into the
run directory; classes without validation samples or predictions are NaN, not 0.
The trainer uses a different MLflow schema and does not implement the modern
classifier champion-comparison workflow. An instance trains or tunes once.

## Hyperparameter studies with Optuna

The SupCon and CE stages can sample their settings with
[Optuna](https://optuna.org/). A study configuration is an ordinary stage
configuration. Some of its values are replaced by search tags, and a `tuning`
section holds the study settings. Each trial resolves the tags to one concrete
configuration, trains it with the existing trainer, and is ranked by that
trainer's tracked metric and mode.

[`train_classifier_config.yaml`](configs/train_classifier_config.yaml) is a
grid study over the head mode. For a sampled study, add tags and a `tuning`
section to a copy of
[`train_supcon_config.yaml`](configs/train_supcon_config.yaml) or
[`train_classifier_config.yaml`](configs/train_classifier_config.yaml):

```yaml
# Fragments within a standalone SupCon configuration:
optimizer:
  name: AdamW
  parameters:
    lr: !suggest-float {low: 1.0e-5, high: 1.0e-3, log: true}
dropout: !suggest-categorical {choices: [0.0, 0.1, 0.3]}

tuning:
  study_name: supcon-lr-dropout
  storage: sqlite:///optuna.db  # null = in-memory, cannot be resumed
  n_trials: 20                  # Trials to run in this invocation.
  sampler:
    name: TPESampler
    parameters: {seed: 42}
  pruner:                       # null = never prune
    name: MedianPruner
    parameters: {n_warmup_steps: 3}
  load_if_exists: true          # Optional, default false.
  timeout: null                 # Optional wall-clock budget in seconds.
```

```bash
smartrodent train-supcon path/to/supcon_study.yaml
smartrodent train-classifier path/to/classifier_study.yaml
```

### Search tags

Parameters are named by their full dotted path, for example
`optimizer.parameters.lr` or `head`.

| Tag | Settings | Optuna call |
| --- | --- | --- |
| `!suggest-float` | `low`, `high`, optional `step` and `log` | `trial.suggest_float` |
| `!suggest-int` | Integer `low`, `high`, optional `step` and `log` | `trial.suggest_int` |
| `!suggest-categorical` | `choices`: a nonempty list of unique YAML values, including lists, mappings and `null` | `trial.suggest_categorical` over the choice indices |
| `!coupled` | `target`: full dotted path of a `!suggest-categorical`; `values`: one per choice | None. The value follows the target's sampled choice. |

Settings are strict. Booleans or fractional values for integer bounds,
nonfinite bounds, unknown keys, and a range that is not a multiple of `step`
are rejected, not coerced. A study needs at least one `!suggest-*` tag. A tag
stands for one setting: it cannot replace a whole configuration section, and no
tag can appear inside a categorical choice or a coupled value. A grid study uses
only categorical tags and `sampler: {name: BruteForceSampler}`, which runs every
combination once and then stops; set `n_trials` to at least the number of
combinations. For example, a classifier study can tie `freeze` to a sampled head
mode:

```yaml
encoder: {checkpoint: runs/supcon/best.ckpt}
head: !suggest-categorical {choices: [linear, full]}
freeze:
  prefixes: !coupled
    target: head
    values: [[network], [network.model.0, network.model.1]]
  batchnorm: eval
```

Settings that define comparability or locations cannot be searched:
`tracked_metric`, `tracked_mode`, `validation_metrics`, `train_dataset`,
`validation_dataset`, `class_names`, `output_directory`, and `mlflow`. SupCon
studies also keep `temperature` fixed. A study requires `validation_dataset`,
because trials are ranked on validation data. Encoder checkpoints and template
files of every trial must lie outside the study's `output_directory`, where
trials write their artifacts.

### The `tuning` section

| Key | Meaning |
| --- | --- |
| `study_name` | Optuna study name; also the resume key in persistent storage. |
| `storage` | Optuna storage URL such as `sqlite:///optuna.db`, or `null` for an in-memory study. Relative SQLite paths depend on the working directory. |
| `n_trials` | Positive number of trials to run in this invocation; a resumed study adds that many. |
| `sampler` | `name` of a concrete class in `optuna.samplers` and its constructor `parameters` (default `{}`). |
| `pruner` | `name` of a class in `optuna.pruners` with `parameters`, or `null` to never prune. |
| `load_if_exists` | Optional, default `false`. Resume an existing study of the same name instead of failing. |
| `timeout` | Optional positive seconds. Optuna starts no new trial after this budget. |

Sampler and pruner settings are constructed while the configuration loads, so
a wrong name or parameter fails before any training.

### Prevalidation, trials, and selection

Before the first trial, the study builds a reference configuration with every
parameter at its first choice or low end. It then builds one candidate per other
choice or high end, varying one parameter at a time. An invalid bound or choice
therefore fails immediately and names the parameter. Invalid *combinations* of
individually valid values are found only when sampled.

Each trial trains in its own `trial_NNNN` directory under `output_directory`.
After each epoch the trainer reports its tracked validation value to the
pruner, so a configured pruner can stop unpromising trials early.

The study logs `trial N/M started` and `finished` (tracked metric and value) or
`failed` (error) lines with the decoded parameter values, where N counts the
trials of this invocation and M is `n_trials`; categoricals show the choice, not
Optuna's index. Optuna's own logging is lowered to WARNING for that reason. The
two-stage pipeline additionally logs `Stage 1/2: SupCon`, the selected SupCon
checkpoint (metric, value, epoch, and the first 12 characters of its SHA-256),
and `Stage 2/2: classifier`. All of this goes to the console and `training.log`.

| Trial outcome | Effect |
| --- | --- |
| Completed | Ranked by the configured tracked metric and direction. |
| Pruned | Recorded as `PRUNED`; the study continues. |
| Invalid sampled combination, for example a freeze that does not fit the head | Recorded as `FAIL` with its error; the study continues. |
| Nonfinite loss or tracked metric (`FloatingPointError`) | Recorded as `FAIL`; the study continues. |
| Any other error | Recorded as `FAIL`, `study.yaml` is written, and the error stops the study. |

The winner is the best completed trial over the whole study, including trials
from earlier invocations; exact ties keep the earliest trial. A study with no
completed trial raises an error. `study.yaml` in `output_directory` is rewritten
after every trial. It lists each trial's number, state, sampled parameters,
value, intermediate values, result, and error, plus the selected trial.
Reported parameters are the sampled values; for categorical parameters, Optuna's
own storage holds the choice index.

```text
<output_directory>/
  study.yaml
  training.log       # Written by the training command (standalone studies)
  trial_0000/        # Same artifacts as one standalone SupCon or CE run
  trial_0001/
  ...
```

### Resuming a study

With persistent `storage` and `load_if_exists: true`, rerunning the same
configuration resumes the study and runs another `n_trials`. A resumed study
must match what was recorded when it was created. Otherwise it is refused, and
you need a new `study_name` and `output_directory`:

- the search space (distributions, categorical choice values, and couplings),
- the objective: tracked metric, mode, and resolved validation path,
- the stored optimization direction,
- for classifier studies, the SHA-256 of every encoder checkpoint, so moving an
  unchanged file is allowed.

An existing study with `load_if_exists: false` is refused rather than extended.
An `output_directory` whose `study.yaml` names another study is also refused,
because its trial directories would be overwritten.

### Studies in the two-stage pipeline

The two-stage root accepts a `tuning` mapping with one optional entry per
stage. A stage named there runs as a study. An omitted stage runs once and
must not contain search tags, and an empty `tuning` mapping is an error. Stage
sections must not contain their own `tuning` key.

```yaml
classifier:  # No `encoder` key: the pipeline supplies the winning SupCon best.ckpt.
  head: !suggest-categorical {choices: [linear, full]}
  freeze:
    prefixes: !coupled
      target: classifier.head  # Full path from the root.
      values: [[network], [network.model.0, network.model.1]]
    batchnorm: eval
  optimizer:
    name: AdamW
    parameters:
      lr: !suggest-float {low: 1.0e-4, high: 1.0e-2, log: true}
  # ... remaining classifier settings ...

tuning:
  classifier:  # Add supcon: for a SupCon study; an omitted stage runs once.
    study_name: two-stage-classifier
    storage: sqlite:///optuna.db
    n_trials: 10
    sampler: {name: TPESampler, parameters: {seed: 42}}
    pruner: null
```

- A single SupCon run writes to `<output_directory>/supcon/`; a SupCon study
  writes `study.yaml` and `trial_NNNN/` there. The winning `best.ckpt` becomes the
  encoder.
- A classifier study is keyed by the selected encoder. It runs in
  `<output_directory>/classifier/<key>/` under the study name
  `<study_name>-<key>`, where `<key>` is the first 12 hex characters of the
  encoder's SHA-256. A new SupCon winner therefore starts a fresh classifier
  study, and an unchanged winner can resume its own.
- SupCon-study storage and output conflicts are checked before any training.
  One case still fails late: a persistent classifier study with
  `load_if_exists: false` whose rerun selects the same encoder fails only after
  SupCon has trained.
- Inputs of every classifier trial must lie outside
  `<output_directory>/classifier/`, because the study directory is only known
  once SupCon has selected the encoder.

### Studies and MLflow

With `mlflow` configured, a standalone study opens one parent run, named after
its `output_directory`. Each trial is a nested child run. The parent logs
`study.yaml` and a `best_validation_<tracked_metric>` metric. In the two-stage
pipeline, trials are children of the pipeline run instead.

With a classifier registry configured, every completed trial registers its
model. Only the study winner is compared against the
champion alias, after all trials, using the
[promotion rules](#registration-and-classifier-champion-promotion). SupCon
trials follow standalone SupCon registration semantics. Two-stage SupCon trials
are never registered.

## Checkpoints, results, and model cards

### Modern experiment artifacts

Both stages write the same files into their output directory. The training
commands add one more file, `training.log`, which belongs to the command's
`output_directory` rather than to each stage:

| Artifact | File |
| --- | --- |
| Concrete owned configuration | `config.yaml` |
| Epoch metrics and hyperparameters | `metrics.csv`, `hparams.yaml` |
| Console and log-file output of the command (`train-supcon`, `train-classifier`, `train-two-stage`) | `training.log`: INFO messages incl. Lightning's and Python warnings, with `logging.suppress` messages kept here but hidden on the console. Standalone run: the output directory; study: the study root next to `study.yaml`; two-stage run: the root `output_directory`, not the stage directories. Messages are appended on a rerun. |
| Latest weights | `last.ckpt` |
| Selected best weights | `best.ckpt` |
| Selected snapshot cards | `best.model_card.yaml` / `.md` |
| ONNX export (with `onnx_export`) | `best.onnx` (SupCon: encoder features; CE: class probabilities) |
| Native YOLO classifier (CE with `native_checkpoint: true`) | `best.pt` |

Checkpoints are Lightning `.ckpt` files: the task's saved hyperparameters (the
encoder's component spec, optimizer, scheduler, freeze policy and, for CE, the
label mapping) plus weights. `SupConTask.load_from_checkpoint` and
`ClassifierTask.load_from_checkpoint` rebuild the module without the original
starting weights. Ties in the best checkpoint go to the earliest epoch. Old
SupCon `best.pt` files cannot be used as encoders. The native `best.pt` is an
Ultralytics checkpoint of the best epoch, built through the encoder's
`to_native`, and is what registration logs for YOLO classifiers.

For a two-stage experiment with a SupCon study and a single classifier run:

```text
<output_directory>/
  config.yaml
  selection.yaml
  training.log               # Written by train-two-stage
  supcon/
    study.yaml
    trial_0000/              # One directory per SupCon trial
      config.yaml
      metrics.csv
      hparams.yaml
      last.ckpt
      best.ckpt
      best.onnx              # Only with onnx_export
      best.model_card.yaml
      best.model_card.md
    trial_0001/
      ...
  classifier/                # A single classifier run
    config.yaml
    metrics.csv
    hparams.yaml
    last.ckpt
    best.ckpt
    best.pt                  # Only with native_checkpoint
    best.onnx                # Only with onnx_export
    best.model_card.yaml
    best.model_card.md
```

A single SupCon run writes its artifacts directly under `supcon/`. A classifier
study writes `study.yaml` and `trial_NNNN/` under `classifier/<encoder key>/`.
Selection summaries identify the results of the current invocation, including
winning paths, scores, and selected-encoder identity; selection does not scan
old checkpoints to infer a winner. Completed artifacts/registry versions may
remain after a later failure. Use a fresh output root for a new experiment and
do not write concurrently to one run directory.

Lightning writes the checkpoints; none of this is a transaction across all
artifacts or provides power-loss durability guarantees, and arbitrary old outputs
are not pruned.

### Reloading without the original starting weights

Both stages reload without the original starting weights or notebook session:

```python
from ultralytics import YOLO
from smartrodent.training.lightning.classifier_task import ClassifierTask
from smartrodent.training.lightning.supcon_task import SupConTask

supcon = SupConTask.load_from_checkpoint(
    "runs/supcon_standalone_xl_srilanka_lr-00001/best.ckpt", map_location="cpu"
)
encoder = supcon.encoder.eval()  # features: (B, feature_dim), RGB in [0, 1]
classifier = ClassifierTask.load_from_checkpoint(
    "runs/classifier_xl_srilanka/trial_0000/best.ckpt", map_location="cpu"
).eval()
print(classifier.label_names)  # Species name -> integer ID.
# With native_checkpoint: true, Ultralytics loads the best.pt next to it:
native = YOLO("runs/classifier_xl_srilanka/trial_0000/best.pt", task="classify")
```

Custom encoder modules must be importable wherever a checkpoint is loaded:
checkpoints store the encoder's `module:attr` spec. No model is pickled (D13):
a registered version's source is the run's own `best_model/` artifact folder
(checkpoint, ONNX, config, cards), already logged to the run; loading it means
loading that checkpoint into the task class named by the stage, which needs
only the current code, not the module path the model was trained under.

### Sharing ONNX exports

With `onnx_export` set, every run exports its selected `best.ckpt` to ONNX next
to it (`best.onnx`), before any MLflow publication; a failed export, including a failed
onnxslim simplification, fails the run and leaves no ONNX file. A recipient
needs only `onnxruntime`, `numpy`, and an image library, not PyTorch,
Ultralytics, or this package.

| | CE classifier `best.onnx` | SupCon `best.onnx` |
| --- | --- | --- |
| Exporter | One Torch ONNX path (Ultralytics' `torch2onnx`) for both | the same |
| Input | `images` | `images` |
| Output | `probabilities`: softmax class probabilities, N x classes | `embeddings`: encoder features (before the projector), N x `embedding_dim` |
| Metadata | `names`, `task`, `batch`, `stride`, `channels`, plus the common keys below | `embedding_dim`, plus the common keys below |

Common metadata keys: `opset` (also declared in the file's `opset_import`), `imgsz`,
`checkpoint_sha256` of the `best.ckpt`, and `input`. The classifier file loads in
`YOLO(path, task="classify")` for images whose size is a multiple of 32.

Both expect the same input: RGB, float32 in `[0, 1]`, N x 3 x S x S, with S
from the `imgsz` metadata. Resize (stretch, not crop) to S x S; there is no
mean/std normalization. Training resizes with torchvision, so another resize
implementation can shift outputs slightly. Without `dynamic: true`, N is fixed
at 1. Both use Ultralytics' default opset for the installed PyTorch (currently
18), so the two files always agree.

```python
import ast
import numpy as np
import onnxruntime
from PIL import Image

session = onnxruntime.InferenceSession(
    "weights/best.onnx", providers=["CPUExecutionProvider"]
)
metadata = session.get_modelmeta().custom_metadata_map
height, width = ast.literal_eval(metadata["imgsz"])
image = Image.open("mouse.jpg").convert("RGB").resize((width, height), Image.BILINEAR)
batch = (np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255)[None]
(output,) = session.run(None, {"images": batch})
names = ast.literal_eval(metadata["names"])  # CE classifier only.
print(names[int(output.argmax(axis=1)[0])])
```

To hand a registered classifier to `sentinel-rat-ml-pipeline`, `smartrodent export-onnx`
writes a bundle (schema 1) from MLflow instead of from a local checkpoint:

```bash
smartrodent export-onnx configs/export_onnx_bundle_srilanka.yaml
```

It resolves the registered model's `champion` alias (the `alias` setting) or an
explicit `version`, and downloads `best.onnx`, `best.model_card.md` and
`config.yaml` from the source run's `best_model` artifacts, so the run must have
been tracked (`mlflow`) with `onnx_export` set. The output directory must be new or empty;
an unmet precondition raises `OnnxBundleError` before anything is written (a
`config.yaml` without the `transforms` keys it needs, or a failing MLflow call,
raises a different exception, again before anything is written). The
bundle holds:

- `model.onnx`: the classifier's `best.onnx`.
- `README.md`: the run's Markdown model card.
- `config.yaml`: the manifest, with `schema_version: 1`, `role: classifier`,
  `info` (registered model name and version), `model_file`, `opsets`, the single
  `input` and `output` (name, dtype, shape; the output adds
  `score_semantics: probabilities`), `classes` and `preprocessing`.
  The `preprocessing` list describes the run's validation transform (built from
  the logged `transforms` settings) as ordered torchvision v2 steps with their
  constructor arguments.

`classes` is the configured `taxonomy` (label to `Taxon` fields `kingdom`,
`phylum`, `class_name`, `order`, `family`, `genus`, `species`, `common_name`)
in the graph's output order. The taxonomy labels must equal the model's
`names` metadata exactly; missing or extra labels and unknown `Taxon` keys are
errors.

For library-driven execution, use `SupConExperiment(configuration).run_with_result()`,
`ClassifierExperiment(configuration).run_with_result()`,
`run_stage_from_yaml(SupConExperiment, path)`, `run_stage_from_yaml(ClassifierExperiment, path)`
(`smartrodent.training.pipelines`, dispatching to a study or a single run), or
`run_two_stage(configuration)`. These **execute training**. Studies
return a `StudyResult` with every completed trial result and the selected one. The
single-experiment `run()` methods return `last.ckpt`; structured results expose
best/last paths, best epoch/value, tracked metric/direction, validation identity,
and tracking information.

### Bundles from Ultralytics checkpoints

`smartrodent export-ultralytics` turns an Ultralytics `best.pt`
(classifier or detector) into a bundle without MLflow:

```bash
smartrodent export-ultralytics configs/export_ultralytics_bundle.yaml
```

It exports a copy of the checkpoint, so the run folder is not touched, at the
training image size. Detectors are exported with NMS built in (`nms=True`, IoU
0.5), so the graph returns final `[batch, 300, 6]` rows; their required
`confidence` setting is the minimum score it keeps. It is recorded in the model
card and in the ONNX metadata `conf`, not in `config.yaml`, which the service
reads strictly. The output directory must be new or empty, and an unmet
precondition raises `OnnxBundleError` before anything is written. The bundle holds:

- `model.onnx`: the export, with its `description` metadata (which names the
  local training data) replaced by `info.description`.
- `README.md`: the model card, generated from `model_card_template` with Hugging
  Face front matter. The exporter fills the model, classes, validation metrics
  and provenance (checkpoint name, SHA-256); everything else is your text.
- `config.yaml`: the manifest. A classifier lists the `taxonomy` in output order
  and resizes and center-crops. A detector lists its labels, declares
  `box_coordinates: input_pixels` and stretches the image to the input size
  (Ultralytics letterboxes; the effect on accuracy is not measured).

### Model cards and representation evaluation

[`configs/model_card_template.yaml`](configs/model_card_template.yaml) supplies
editable narrative and the `model`, `validation`, and `provenance` mappings.
Training populates class mappings, selected checkpoint identity/epoch/SHA-256,
validation results, Git commit, optional dataset revision, encoder provenance,
and available MLflow run/model/version IDs. Optional tracking/data identifiers
remain `null` when unavailable. Narrative fields are preserved; `model_card_template` selects another
compatible template.

Cards are saved beside `best.ckpt`. Tracking uploads best-model artifacts; registry
publication also attaches cards to the logged model and uses the Markdown as
the model-version description. A Git commit tag identifies HEAD, not a snapshot
of uncommitted source changes.

Generic rendering is also available independently:

```python
from pathlib import Path
from smartrodent.core.model_card import load_card_template, render_model_card

card = load_card_template(Path("configs/model_card_template.yaml"))
card["model"]["name"] = "rodent-species"
markdown = render_model_card(card)
```

[`notebooks/supcon_training.ipynb`](notebooks/supcon_training.ipynb) uses the
library evaluation helpers to compare pretrained pooled, trained pooled, and
trained projected representations on the same balanced image subset. Set its
checkpoint/data paths to the experiment being inspected.

## DVC workflow

### Declared graph versus current example paths

[`dvc.yaml`](dvc.yaml) declares the iNaturalist processing branch and an
independent LILA download:

```text
download_inaturalist
  -> filter_animal -> filter_flying_bird -> filter_snake
  -> materialize_filtered_data -> reconcile_filtered_data
  -> split_dataset -> sample_training_dataset
       -> create_yolo_detector_dataset
       -> create_yolo_classifier_dataset

train_yolo_detector, train_yolo_classifier, tune_yolo_classifier
  (read the stage-8 `_srilanka` dataset roots named in their configs)

download_lila  (independent)
```

Classifier training (SupCon, CE, two-stage) is not a DVC stage: DVC tracks
data, while MLflow tracks training runs and models.

**The graph is not currently a guarantee that all supplied config paths line
up.** Several configs target Sri Lanka directories ending in `_srilanka`, while
DVC declares unsuffixed paths. For example, `filter_animal` declares
`datasets/inaturalist`/`datasets/stage1_filtered_animal`, but its YAML reads
`datasets/inaturalist_srilanka` and writes
`datasets/stage1_filtered_animal_srilanka`. The detector-creation config
currently reads stage 6 and writes `stage8_yolo_detector_not_oversampled`,
whereas its DVC stage declares a stage-7 dependency and `stage8_yolo_detector`
output. Align configs and stage `deps`/`outs` for the intended dataset before
reproduction; DVC does not rewrite paths inside YAML for you.

The three modern training commands (`train-supcon`, `train-classifier`,
`train-two-stage`), the ONNX bundle export, downsampling, and thermal
filtering **do not currently have DVC stages**. Execute those directly or explicitly add a suitable stage
when integrating them; do not assume `dvc repro` runs them.

### Inspect, reproduce, and share

Inspect the declared graph/status without executing its stages:

```bash
dvc dag
dvc status
```

Once paths, inputs, backends, and the manual-review outputs are ready, reproduce
one desired target:

```bash
# Executes the target and required out-of-date upstream dependencies.
dvc repro train_yolo_detector
# Or just the configured acquisition target and its dependencies:
dvc repro download_lila
```

`dvc repro` is not a dry run. It can download large datasets/weights, run VLM or
SpeciesNet inference, replace managed outputs, and train/export models. A bare
`dvc repro` considers the whole declared pipeline, including both download
branches and detector training. Human decisions needed by reconciliation must
already exist; automatic reproduction cannot replace review.

DVC uses declared dependencies, parameters, output hashes, and a generated
`dvc.lock` to decide what needs reproduction or restoration from cache. The
download stages declare YAML parameter sections; most other stages list their
whole config as a dependency. Only declared dependencies are tracked, so code
changes outside a stage's listed files are not automatically complete
invalidation signals.

With an intentionally configured remote, `dvc push` uploads cached outputs and
`dvc pull` restores them. These are explicit transfer/write operations, not
inspection commands. Keep remote credentials out of Git. Version the intended
source/configuration/DVC metadata separately from large image/model artifacts;
DVC caching and MLflow tracking have distinct roles. Shared remote definitions
can live in `.dvc/config`; keep machine-specific credentials in environment or
local configuration such as `.dvc/config.local`, not committed metadata. This
README does not assume a remote is configured.

## MLflow workflow

### Configure tracking and open the UI

Modern SupCon, CE, and two-stage configs accept:

```yaml
mlflow:
  tracking_uri: sqlite:///mlflow.db
  experiment_name: rodent-experiments
  registered_model_name: rodent-classifier  # null disables registry publication
  champion_alias: champion
  dataset_revision: null  # Optional immutable input-data revision
```

Omit `mlflow` or set it to `null` to disable tracking/publication. With tracking
on and `registered_model_name: null`, run metrics and best-model artifacts are
still logged. Use an HTTP(S) tracking-server URI instead of SQLite when working
with a remote service. Keep authentication in the environment/service setup,
not committed configuration files.

From the same working directory used for a relative SQLite URI, start the local
UI in another activated terminal:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open <http://127.0.0.1:5000>. A local SQLite backend does not require a separate
server for training to log to it. Starting the UI/server can initialize backend
files. `mlflow.db` holds tracking/registry metadata; artifact payloads live in
the backend's artifact store, not inside the database. Preserve both when moving
or backing up experiments. Relative database/artifact locations depend on the
working directory.

### Run ownership and logged data

- **Standalone SupCon or CE run:** one root run.
- **Two-stage:** one pipeline parent with SupCon and classifier child runs.
  The parent logs configuration/selection summaries; children log stage metrics
  and selected best-model artifacts. SupCon children are encoder candidates,
  not registered CE classifier versions.
- **Optuna study:** standalone, one study parent run with one child run per
  trial. In the two-stage pipeline, trials are children of the pipeline run. See
  [Studies and MLflow](#studies-and-mlflow).

Runs record stage-specific parameters and epoch metrics, selected best values
and epochs, source Git/data tags, and best checkpoint/cards. The checkpoint, cards, the run's `config.yaml` and, with
`onnx_export`, `best.onnx` are stored under the run's `best_model` artifact path.
Both stages log their epoch metrics
(`ce_loss_mean` and the sklearn aliases, or the four `supcon_loss_*` statistics, plus the `train_*` training statistics when validating) through Lightning. Local
`config.yaml`, `metrics.csv` and `hparams.yaml` remain useful independently of the tracking UI.

Modern experiments own their MLflow run contexts. An unrelated active run or
`MLFLOW_RUN_ID` requesting implicit resumption is rejected rather than silently
reused. A supplied `dataset_revision` is recorded, not automatically discovered
from DVC; set it deliberately when comparing versioned input data.

### Registration and classifier champion promotion

Modern CE publication and ranking are separate:

1. Each run's or trial's `best_model/` artifacts (checkpoint, ONNX, config,
   cards, and `best.pt` for `native_checkpoint: true`) are logged to the run,
   then registered as a version whose source is that artifact folder (no
   model is pickled, D13), with comparison metadata as version tags.
2. A study defers alias movement until **all** trials have trained and
   published successfully. A trial failure that stops the study prevents
   promotion of a partial winner; already created runs/versions are not rolled
   back.
3. The local validated winner is compared with the version currently referenced
   by `champion_alias`. If no incumbent exists, the validated winner can become
   the champion.
4. Historical comparison requires matching metric name, exact scorer/options,
   direction, resolved validation-split path, canonical class population,
   validation status, and dataset revision (including whether it is absent).
5. Promotion requires **strict improvement**. A historical tie retains the
   incumbent. Missing/legacy/incompatible metadata raises an error instead of
   silently overwriting the alias. Choose another model/alias or explicitly
   resolve the historical metadata when that is intended.

Training-only CE runs can be registered but are not promoted as validated
champions. The pipeline's `selection.yaml` and a classifier study's `study.yaml`
distinguish the local winner from the retained or
promoted registered champion; the best model in this invocation need not beat
the historical one. Remote publication is not transactional across model
version creation, artifact upload, metadata, and alias updates.

Standalone **SupCon registration has different semantics**: it publishes each
run's best model and assigns the alias for validated runs, without CE's strict
historical comparison or study-wide deferred promotion. Use separate registry
names for encoders and final CE classifiers. Two-stage orchestration disables
SupCon registration and applies the CE policy to classifier candidates only.

### Ultralytics trainer tracking

The `train-yolo` and `tune-yolo` commands use this distinct schema:

```yaml
mlflow:
  tracking_uri: sqlite:///mlflow.db
  train_experiment_name: yolo-training
  tune_experiment_name: yolo-tuning
```

The trainer selects the operation's experiment, sets MLflow process settings,
and enables Ultralytics' MLflow integration; without an `mlflow` section it
switches that integration off. Its native callbacks/logging and
output/export behavior are separate from the modern model-card/champion
workflow; the modern registry fields do not belong in this mapping.

## Testing

Install the development and experiment extras, activate the environment, and
run from the repository root. For the ordinary isolated suite with line and
branch coverage, excluding live integration markers:

```bash
pytest -q -m 'not network and not vlm_integration and not speciesnet_integration' \
  --cov=smartrodent --cov-report=term-missing --cov-branch
```

For a line-coverage-only report, omit `--cov-branch`. Hypothesis is a first-class
part of the tests. A bare `pytest` includes network-marked tests unless they are
explicitly deselected; it does not execute the full DVC production pipeline.

| Marker | Execution requirements |
| --- | --- |
| `network` | Live API/network tests; select with `pytest -m network`. |
| `vlm_integration` | Real Ollama/vLLM inference; opt in with `SMARTRODENT_RUN_VLM_INTEGRATION=1 pytest -m vlm_integration`. Use `-k ollama` or `-k vllm` to select a backend. |
| `speciesnet_integration` | Real SpeciesNet inference; opt in with `RUN_SPECIESNET_INTEGRATION=1 pytest -m speciesnet_integration`. `SPECIESNET_MODEL` can select local weights. |

VLM tests accept `SMARTRODENT_OLLAMA_MODEL`, `SMARTRODENT_VLLM_MODEL`,
`SMARTRODENT_VLLM_GPU_MEMORY_UTILIZATION`, `SMARTRODENT_VLLM_MAX_MODEL_LEN`,
`SMARTRODENT_VLLM_MAX_NEW_TOKENS`, `SMARTRODENT_INTEGRATION_RODENT_IMAGE`, and
`SMARTRODENT_INTEGRATION_EMPTY_IMAGE` overrides. Integration tests can download
weights and use substantial GPU resources; enable them intentionally.

## Troubleshooting and limitations

| Symptom | Check |
| --- | --- |
| Package/module import fails | Activate the editable project environment; include `experiments` for the documented CLI environment, even if tracking is disabled. |
| Config or input path is not found | Run from the repository root or use appropriate absolute paths; paths are not rebased to the YAML directory. Sample configs refer to existing local datasets/checkpoints, not bundled assets. |
| Unknown YAML tag | Only the training CLIs/library loaders accept the study tags (`!suggest-*`, `!coupled`); other commands and tags are plain YAML. |
| Dataset class is missing/empty | Verify exact species-directory names, selected population, split paths, and indexed suffixes. Modern datasets default to `.jpg` and `.png`. |
| Encoder or head setup fails before training | Check that freeze/reinitialization prefixes exist in the encoder, that `head: full` and `native_checkpoint` are used with an encoder that offers `reinitialize_post_pooling`/`to_native`, and that the checkpoint was written by this version (old SupCon `best.pt` files cannot be used). |
| CUDA/backend failure | Check installed hardware/runtime and the modern `trainer.accelerator`/`devices` settings; the Ultralytics commands take the device from `device` in the config and do not mask GPUs. |
| Search tag rejected with "add a tuning section" | A configuration without `tuning` (two-stage: without a `tuning` entry for that stage) is a single run. Add the section or replace the tags with values. |
| Study refuses to start or resume | The `study_name` already exists without `load_if_exists: true`, or its stored search space, objective, direction, or encoder checksums differ. Use a new `study_name` and `output_directory`. |
| Study ends with no completed trial | Inspect each trial's `state` and `error` in `study.yaml`; pruned and failed trials are never selected. |
| `OnnxBundleError` from `export-onnx` | The output directory is not empty; the alias or version is not in the registry; the source run has no `best_model/best.onnx`, `best.model_card.md` or `config.yaml` (it was trained without `onnx_export` or tracking, or before `config.yaml` was logged to the run); or the `taxonomy` labels differ from the model's labels. Nothing is written in these cases. |
| `OnnxBundleError` from `export-ultralytics` | The output directory is not empty, the task is not `classify` or `detect`, a detector has no `confidence`, or the `taxonomy` labels differ from the classifier's labels. Nothing is written in these cases. |
| No validated winner or champion | Check validation configuration; training-only results are not validated candidates. |
| Champion metadata rejected | Compare scorer/options, split identity, labels, direction, and revision; do not erase provenance simply to force promotion. |
| DVC reports missing outputs or ignores a changed input | Compare the command's configured paths with declared `deps`/`outs` and listed code dependencies; current example configs and graph are not fully aligned. |
| Rerun replaced outputs or failed after partial publication | Use a new output root; inspect the current summary, completed artifacts, and tracking runs. There is no automatic resume or cross-artifact/registry rollback. |
| Checkpoint best-state publication fails on a filesystem | Modern checkpoint storage requires hard-link support and a single writer per run directory. |
