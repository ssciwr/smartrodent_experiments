# Architecture review: `src/smartrodent`, `scripts/`, test structure

**Warning: do not run `dvc repro` on reconcile or anything downstream of it before reading B0.**

Branch `supcon-modifications`, HEAD `9346c8e`. No code was changed. The test suite was not run.
Evidence: full reading of `src/` and `scripts/`, an AST import scan, a structural scan of `tests/`,
and throwaway probes on temporary data (nothing under `datasets/` was touched).

Line references are `file:line`; unless a path is given, files are in `src/smartrodent/`.

## 0. How the target shape applies to this repository

| Target item | Situation here |
| --- | --- |
| One entry point (main and api) | There are 15 scripts and no `main` module. The only "API" is the library as used from Python. |
| Layer contracts | No `import-linter` configuration exists. |
| Persisted module paths | A pickled registered classifier stores `smartrodent.classifier_task.ClassifierTask`, `components.ComponentSpec`, `encoders.FreezePolicy`, `experiment_results.Objective` and `metrics.ValidationMetrics` (verified by pickling a task). With a scheduler it also stores `training_optimization.SchedulerPhase`; YOLO encoders, including published SupCon encoders, store `yolo_encoder.YoloEncoder` and `yolo_encoder._PooledFeatures`. Config and checkpoint names such as `YoloEncoder`, `SpeciesNetDetector` and `OllamaBackend` are looked up in their module's namespace. Moving these modules breaks old pickled models, and shim modules are forbidden. **Decided (D7): break them.** Stems become sub-packages (P11). **Decided (D13):** no model is pickled any more (U7). Registry versions point at the run's Lightning checkpoint and ONNX file. Lightning checkpoints store plain-data hyperparameters and bare class names only. |

## 1. Layer mapping

Each stem becomes a sub-package of `smartrodent` in P11 (D7). The layout is in 6.1.

| Layer | Modules | Why it is its own stem |
| --- | --- | --- |
| **entry** | `scripts/*.py` (target: one `smartrodent` CLI, see 5.5) | Argument parsing, logging setup, process settings. |
| stem **acquisition** | `inaturalist`, `lila`, `http_session` | Network in, per-species record trees out. Only user of `http_session`. |
| stem **curation** | `vlm_filter`, `dataset_splitting`, plus the logic now in the materialize, reconcile, filter, split and downsample scripts | Record tree in, record tree out. They change together when the records convention changes. |
| stem **cropping** | `yolo_dataset_creation` | Depends on SpeciesNet; turns record trees into image datasets. |
| stem **training** | new `method` (`TrainingMethod` base) and one sub-package per framework | Training framework is an extension point (D14). A new framework (e.g. Keras) is a new sibling sub-package; no existing code changes. Frameworks never import each other. |
| ↳ framework **training.lightning** | `classifier_task`, `classifier_training`, `classifier_champions`, `supcon_task`, `supcon_training`, `stages`, `stage_configurations`, `stage_experiment`, `stage_runner`, `experiment_results`, `experiment_support`, `hyperparameter_search`, `search_space`, `training_studies`, `two_stage_training`, `training_optimization`, `metrics`, `datasets`, `encoders`, `yolo_encoder`, `onnx_export` | One experiment flow. The two-stage pipeline composes SupCon and classifier, so they stay in one framework. |
| ↳ framework **training.ultralytics** | `yolo_training` | Ultralytics owns the loop and shares no code with lightning. |
| stem **bundle** | `onnx_bundle`, `ultralytics_bundle` (uncommitted) | Delivers to `sentinel-rat-ml-pipeline`; reads published files, trains nothing. |
| stem **evaluation** | `eval` | Used from Python only; imports nothing but settings types. |
| **core** | `training_validation` (to be renamed `settings`, see 9.1), `config_loading`, `components`, `logging_setup`, `transforms`, `model_card`, `output_paths`, `base`, new `records` | Used, or about to be used, by more than one stem. `model_card` is needed by the Ultralytics exporter; `output_paths` by P7. |

**Result: with this mapping there is no import between sibling stems today.** What breaks the
target is the package root, logic sitting in the entry layer, and file-level contracts that
imports do not show.

## 2. Current structure

### 2.1 Import graph

This is the state before any phase, plus the uncommitted Ultralytics exporter. The target shape is
in section 5. Thick labelled arrows (`==>`) break the target. Dashed arrows are couplings that are not imports.

```mermaid
flowchart LR
  subgraph entry["entry: scripts/"]
    s_inat[download_inaturalist_data]
    s_lila[download_lila_data]
    s_filter["filter_data_vlm (logic)"]
    s_mat["materialize_filtered_data (all logic)"]
    s_rec["reconcile_filtered_data (all logic)"]
    s_down["downsample_dataset (all logic)"]
    s_split["split_dataset (logic)"]
    s_sample["sample_training_dataset (logic)"]
    s_crop[create_yolo_dataset]
    s_sup[train_supcon]
    s_clf[train_classifier]
    s_two[train_two_stage]
    s_ytr[train_yolo]
    s_ytu[tune_yolo]
    s_exp["export_onnx_bundle (parses config)"]
    s_uexp["export_ultralytics_bundle (parses config, uncommitted)"]
  end

  pkg["smartrodent/__init__"]

  subgraph acq[acquisition]
    inaturalist
    lila
    http_session
  end
  subgraph cur[curation]
    vlm_filter
    dataset_splitting
  end
  subgraph crop[cropping]
    yolo_dataset_creation
  end
  subgraph lit[lightning]
    two_stage_training
    training_studies
    stages
    classifier_training
    supcon_training
    stage_experiment
    stage_configurations
    stage_runner
    classifier_task
    supcon_task
    classifier_champions
    experiment_support
    experiment_results
    hyperparameter_search
    search_space
    training_optimization
    metrics
    datasets
    encoders
    yolo_encoder
    onnx_export
  end
  subgraph ult[ultralytics]
    yolo_training
  end
  subgraph bun[bundle]
    onnx_bundle
    ultralytics_bundle["ultralytics_bundle (uncommitted)"]
  end
  subgraph ev[evaluation]
    eval
  end
  subgraph core[core]
    tv[training_validation]
    config_loading
    components
    logging_setup
    transforms
    model_card
    output_paths
    base
  end

  pkg ==>|S1| vlm_filter & yolo_training
  s_filter ==>|S1| pkg
  s_ytr & s_ytu ==>|S1| pkg
  s_inat & s_lila & s_sup & s_clf & s_two ==>|S7| logging_setup
  s_mat & s_rec & s_down ==>|S2: no feature below| records_files[("records.csv trees")]
  s_exp -.->|S3: unvalidated mapping| onnx_bundle
  s_uexp -.->|S3: unvalidated mapping| ultralytics_bundle

  s_inat --> inaturalist
  s_lila --> lila
  s_split --> dataset_splitting
  s_sample --> dataset_splitting
  dataset_splitting -.->|"config: __main__:compute_oversampling"| s_sample
  s_crop --> yolo_dataset_creation
  s_exp --> onnx_bundle
  s_sup --> supcon_training & stages & stage_configurations & training_studies
  s_clf --> classifier_training & stages & stage_configurations & training_studies
  s_two --> two_stage_training

  inaturalist & lila --> http_session
  two_stage_training --> training_studies & stages & stage_configurations & hyperparameter_search & search_space & encoders & experiment_results & experiment_support
  training_studies --> stages & stage_configurations & hyperparameter_search & search_space & experiment_results
  stages --> classifier_training & supcon_training & stage_experiment & stage_configurations
  classifier_training --> stage_experiment & stage_configurations & classifier_task & classifier_champions & datasets & experiment_results
  supcon_training --> stage_experiment & stage_configurations & supcon_task
  stage_experiment --> stage_configurations & stage_runner & onnx_export & experiment_support & experiment_results
  stage_configurations ==>|S4| classifier_task & supcon_task & stage_runner
  stage_configurations --> encoders & metrics & training_optimization & search_space & experiment_results & experiment_support
  stage_runner --> experiment_results
  classifier_task --> encoders & metrics & training_optimization & experiment_results
  supcon_task --> encoders & datasets & training_optimization & experiment_results
  onnx_export --> classifier_task & supcon_task
  classifier_champions --> experiment_support & experiment_results
  hyperparameter_search --> search_space & experiment_results
  training_optimization --> experiment_results
  encoders --> yolo_encoder
  encoders ==>|"S8: torch _BatchNorm"| torch[("torch private")]
  onnx_bundle -.->|S6: file names and keys| stage_experiment

  inaturalist & lila --> base & config_loading & tv
  vlm_filter & dataset_splitting --> base & config_loading & tv
  vlm_filter --> components
  yolo_dataset_creation --> components & config_loading & tv
  yolo_training --> config_loading & tv
  eval --> tv
  onnx_bundle --> transforms
  ultralytics_bundle --> onnx_bundle & model_card
  two_stage_training --> config_loading & logging_setup & model_card & output_paths & tv
  training_studies --> config_loading
  stage_configurations --> config_loading & components & logging_setup & transforms & output_paths & tv
  stage_experiment --> model_card
  stage_runner --> output_paths
  classifier_training --> transforms & tv
  supcon_training --> transforms & tv
  supcon_task --> transforms & components & tv
  classifier_task --> components & tv
  classifier_champions & experiment_support & experiment_results & search_space & training_optimization --> tv
  hyperparameter_search & encoders --> components & tv
  metrics & training_optimization --> components
  components & transforms --> tv
  transforms --> components
```

### 2.2 Class hierarchy

Library bases other than torch and Lightning modules are left out.

```mermaid
classDiagram
  class Configurable {
    <<Protocol>>
    no consumer S9
  }
  class Filterable {
    <<Protocol>>
    no consumer S9
  }
  class DatasetLoader {
    <<Protocol>>
    no consumer S9
  }
  Configurable <|-- Filterable
  Configurable <|-- DatasetLoader
  Configurable <|-- DatasetSplitter
  Configurable <|-- TrainingDatasetSampler
  Filterable <|-- VLMFilter
  DatasetLoader <|-- InaturalistDataset
  DatasetLoader <|-- LilaDataset
  VLMBackend <|-- OllamaBackend
  VLMBackend <|-- VllmBackend
  Detector <|-- SpeciesNetDetector
  DatasetLayout <|-- DetectorLayout
  DatasetLayout <|-- ClassifierLayout
  UltralyticsTask <|.. DetectTask
  UltralyticsTask <|.. ClassifyTask
  Encoder <|.. YoloEncoder
  class StageConfiguration {
    +artifacts()
    +input_files()
    no objective or encoder S5
  }
  StageConfiguration <|-- SupConConfiguration
  StageConfiguration <|-- ClassifierConfiguration
  class StageExperiment {
    <<abstract>>
    +run_with_result()
    +promote()
  }
  StageExperiment <|-- SupConExperiment
  StageExperiment <|-- ClassifierExperiment
  class ClassifierExperiment {
    +init(configuration, encoder_provenance)
    signature differs from base S5
  }
  Dataset <|-- ImageDataset
  ImageDataset <|-- MultiViewImageDataset
  Dataset <|-- EvaluationImages
  LightningModule <|-- ClassifierTask
  LightningModule <|-- SupConTask
```

**Depth:** no project hierarchy is deeper than 2 (`Configurable → Filterable → VLMFilter`,
`Configurable → DatasetLoader → LilaDataset`). There are no implementation mixins. What is wrong
with the hierarchy is the undeclared contract (S5) and the unused protocol family (S9).

## 3. Findings

### 3.1 Structural

| ID | Severity | Where | Principle | Consequence |
| --- | --- | --- | --- | --- |
| **S1** | High | `__init__.py:3-4`; `scripts/train_yolo.py:7`, `tune_yolo.py:7`, `filter_data_vlm.py:11` | One-way dependencies; no pass-through wrappers | The package root sits under every module and imports two stems. `import smartrodent.lila` or `.dataset_splitting` loads torch, ultralytics, ollama and mlflow (about 3.6 s), and **fails without the `experiments` extra** (reproduced: `No module named 'mlflow'`). The README documents the extra as required instead. |
| **S2** | High | `scripts/materialize_filtered_data.py:30-121`; `reconcile_filtered_data.py:30-161`; `downsample_dataset.py:17-33`; `filter_data_vlm.py:24-77`; `split_dataset.py:14-102`; `sample_training_dataset.py:58-86`; `train_classifier.py:20-32` and `train_supcon.py:28-38` | Entry → feature; SRP; DRY | Pipeline logic lives in the entry layer. The records convention (`<species>/records.csv`, `image_path` relative to the shared root) is reimplemented there and in `inaturalist.py:460-466`, `lila.py:355-358`, `yolo_dataset_creation.py:92-130`, with different discovery (`iterdir` or glob, sorted or not), strictness of `resolve`, and config-snapshot policy. A change to the convention is a many-file edit. |
| **S3** | High | `materialize_filtered_data.py:30-35`; `reconcile_filtered_data.py:79-89`; `filter_data_vlm.py:24-33`; `split_dataset.py:75-80`; `sample_training_dataset.py:58-61`; `downsample_dataset.py:17-20`; `export_onnx_bundle.py:16-17` | Validate at entry; no silent defaults | Six scripts index raw YAML, while the library parses with `extra="forbid"`; the export script passes it unchecked to a constructor (unknown or missing keys raise `TypeError`, value types are not checked). In the six, a missing key surfaces as `KeyError`, partly after output was created. A misspelled optional key is ignored: `species` misspelled sends every species to the filter; `deciding_column_name_start` and `rng_seed` fall back silently. |
| **S4** | Medium | `stage_configurations.py:13, 22, 23` (used at `:110`, `:200-203`, `:233`) | DIP; one-way dependencies inside the stem | The settings module imports the runner and both tasks. Parsing a config pulls in the execution code, and a runner or task change edits configuration. It imports 15 internal modules. |
| **S5** | Medium | `stage_configurations.py:55-158`; `training_studies.py:92-95, 168, 211-217`; `two_stage_training.py:339, 358, 545-547`; `stages.py:15-35` | LSP; OCP | Callers use `.objective` and `.encoder` of a `StageConfiguration`, which declares neither. Only `ClassifierExperiment` accepts `encoder_provenance`, so the study branches on whether the mapping is empty. A SupCon study given provenance would fail every trial: the `TypeError` is caught as an invalid sampled configuration (`training_studies.py:198-204`), so the signature mismatch surfaces only as "no completed trial". A third stage needs edits in the study and the pipeline. `stages.py` adds two module-level values. |
| **S6** | Medium | `onnx_bundle.py:31, 178-182, 244-249`; `experiment_support.py:101-110`; `model_card.py:128-129`; `output_paths.py:30-68` | DRY; explicit contracts | The bundle stem depends on training output through literal names (`best_model/`, `best.onnx`, `best.model_card.md`, `config.yaml`, `transforms.image_size`). `RunArtifacts` owns the names, but two other modules restate them. A rename passes training and fails at export. |
| **S7** | Low | five scripts → `logging_setup` | No skipped layers | Strictly an entry → core edge. A feature wrapper would be a pass-through, so keep it (section 7). |
| **S8** | Low | `encoders.py:11, 167` | No private-name imports | Imports torch's `_BatchNorm`. No internal private imports exist. |
| **S9** | Low | `base.py:14-67` | YAGNI; ISP | Nothing is typed against `Configurable`, `Filterable` or `DatasetLoader`; only implementers and `tests/test_base.py` use them. |

### 3.2 Bugs

Fixing these changes behaviour, so they are not part of the refactoring phases.

| ID | Severity | Where | What happens | Evidence |
| --- | --- | --- | --- | --- |
| **B0** | High | `dvc.yaml:58-72` | `datasets/stage5_materialized_filtered_data_corrected` is declared as an `outs` of reconcile without `persist`, but it holds the tree a person sorts by hand (README, dataset workflow; `reconcile_filtered_data.py:124-131` reads its `imgs/`). DVC removes `outs` before running a stage, so `dvc repro` on reconcile or anything downstream can delete the human decisions. A directory of that name exists in `datasets/`. The current reconcile config points at the `_srilanka` path instead, so aligning `dvc.yaml` with the configs would move the same hazard to that tree. | Declaration read from `dvc.yaml`; removal confirmed by the reviewer in a temporary DVC repository. Contents of `datasets/` not inspected. |
| **B1** | High | `scripts/reconcile_filtered_data.py:127-131` | Images whose suffix is not literally in `allowed_suffixes` are silently left out of the corrected records. The shipped config lists `.jpg`, `.jpeg`; `.JPG` (LILA keeps source file names) and `.png` vanish from the dataset. | Reproduced: `a.jpg`, `B.JPG`, `c.png` kept; only `a.jpg` recorded. |
| **B2** | Medium | `scripts/materialize_filtered_data.py:81-93, 113-121` | A direct rerun after flags changed adds new links and leaves old ones, so an image sits in both `kept/imgs` and `rejected/imgs` while the CSVs say otherwise. Reconcile treats the folders as the human decision. `dvc repro` removes outputs first, direct runs do not. | Reproduced. |
| **B3** | Low | `scripts/reconcile_filtered_data.py:42-50` | A materialized row with a missing value in a numeric `id` or `photo.id` column raises "Association ... has changed" on an unedited tree (NaN does not match NaN in a set); string columns such as LILA ids are not affected. Apart from that, and the `KeyError` for absent columns, the comparison cannot fail, because `corrected` is a subset of the originals. | Reproduced (numeric column). |
| **B4** | Medium | `vlm_filter.py:199-204, 375-380`; `scripts/filter_data_vlm.py:52-61` | One failing request aborts `filter_data`; nothing is written until all species are answered, so hours of inference are lost. | From code. |
| **B5** | Medium | `inaturalist.py:316-320, 371-374` | A photo that is permanently gone raises on every rerun at the same row; the download cannot pass it without editing the CSV. LILA skips 404 (`lila.py:379`). | From code. |
| **B6** | Low | `datasets.py:34, 58, 100` | `.jpeg` and `.JPG` files are not indexed, without a message. Pipeline crops are `.png`; hand-made class folders are affected. | Reproduced. |
| **B7** | Low | `lila.py:308-311, 376-383`; `inaturalist.py:320, 371-372` | Downloads are written in place; a run killed mid-write leaves a truncated file that later runs accept. | From code. |
| **B8** | Low | `stage_experiment.py:111-115`; `experiment_support.py:219-230` | Training needs a Git checkout even without MLflow; elsewhere it fails after the datasets are prepared. The README documents that cards record the commit, not that training requires one. | From code. |

Two specified, tested behaviours that cause trouble (your call, see section 8):

- `reconcile_filtered_data.py:137-138` rejects an empty partition, but materialize creates empty
  partitions for every species. With the shipped `relevant_subdirs: [kept, rejected]`, one
  species with nothing rejected stops the stage (reproduced: `ValueError: Nothing rejected`).
- `materialize_filtered_data.py:61-79` keeps every row when no column matches the prefix
  (reproduced with a misspelled prefix: 0 rows rejected).

### 3.3 Local maintenance costs

- The default direction of `tracked_mode` is written twice: `classifier_task.py:119-122` and
  `stage_configurations.py:247-250`. If they diverge, study ranking and checkpoint selection disagree.
- Module-level variables, which `AGENTS.md` asks to avoid: `classifier_task.py:28`, `logging_setup.py:15`, `onnx_bundle.py:19, 31`, `yolo_training.py:31-32, 131`, `stages.py:28-35`.
- The duplicated rules in section 4 are maintenance costs too.

### 3.4 Test structure

| ID | Where | Cost |
| --- | --- | --- |
| **T1** | `tests/classifier_task_test_support.py` (405 lines), imported by 14 test modules including bundle, logging and script tests | One helper file holds encoders, task builders, config documents, MLflow stores and a pruner. Changes to lightning ripple into other stems' tests. |
| **T2** | `bounded_cpu_threads` is defined in 9 test modules | `conftest.py` states that shared fixtures belong there. |
| **T3** | `test_script_conventions.py:227` patches `smartrodent.UltralyticsTrainer`; `test_onnx_bundle.py:441` replaces `onnx_bundle.ImageTransforms`; further patches name `SpeciesNet`, `YOLO`, `mlflow`, `ollama.Client`, `get_observations_v2` inside modules | Tests pin the pass-through (S1) and module layout. Patching third-party entry points is reasonable; the first two are not. |
| **T4** | `test_epoch_rows.py:210, 211, 235` | Reads private task attributes. |
| **T5** | Curation logic is only testable through `test_script_*`; `test_lightning_training_support.py` covers six modules; `test_eval.py` and `test_encoder_evaluation.py` both cover `eval` and both define `evaluation_images` | Weak test-to-module mapping. |
| **T6** | `tests/conftest.py:47-53` restates `logging_setup.py:15-20` | A new third-party logger is not restored after tests. |
| **T7** | `classifier_task_test_support.py:17, 320` imports and patches the private `mlflow.tracking._model_registry`; `test_script_conventions.py:15-32` fetches the scripts' `_parse_args` by name | An MLflow upgrade or a script rename breaks tests. |

Good: no test module imports another test module, and no test imports a private `smartrodent` name.

## 4. Validation: inputs checked more than once

| # | Checked at | One boundary | Action |
| --- | --- | --- | --- |
| V1 | Reserved trainer keys and `max_epochs`: `stage_configurations.py:110-116`, `stage_runner.py:39-45` | Config parse | Remove the second: a validated trainer-settings type that `StageRunner` accepts. |
| V2 | `early_stopping`: `stage_configurations.py:117-119` builds an `EarlyStopping` only to check it; `stage_runner.py:91` builds it again | Config parse | Keep the object built at parse as a prototype; each run takes a deep copy, so repeated runs still start fresh. |
| V3 | Sampler and pruner: `hyperparameter_search.py:72-75` builds to check, `:364-365` builds again; a SupCon stage study also re-parses `tuning` (`two_stage_training.py:304` → `training_studies.py:76`) | `StudyConfiguration` parse | Same prototype and copy (a test must show two runs sample alike); pass the SupCon settings object on. The classifier study is renamed per encoder (`:275`), so its re-parse stays. |
| V4 | `to_native` and full-head capability: `classifier_task.py:92-96, 150-156`, `encoders.py:253-263`; prefixes: `encoders.py:249-252` and again in `apply` | One rule function in `encoders` | Task and preflight call the same function. Keep the early preflight: it runs hours before the task exists. |
| V5 | Validated settings are dumped and re-parsed: `classifier_training.py:73-86` → `classifier_task.py:89-116`; `supcon_training.py:45-54` → `supcon_task.py:169-183`; metric specs are parsed twice inside the task (`classifier_task.py:113, 134`) | Configuration; raw mappings only from checkpoint hyperparameters | Pass validated objects. Needs `CheckpointEncoder` next to the encoders. Saved hyperparameters stay identical. |
| V6 | `stage_configurations.py:260-262` constructs `ValidationMetrics` (running every scorer) only to read an identity; the task constructs it again (`classifier_task.py:111-116`) | Task | Derive the definition from the validated spec without building scorers; same tag format. |
| V7 | Model card template: `two_stage_training.py:227-229` loads to check, `stage_experiment.py:47-49` loads again | Prevalidation of the run | Loading once would ignore template edits made during SupCon training, so it is not a pure refactoring (decision D8). |
| V8 | SupCon encoder: `two_stage_training.py:357-360` builds it for preflight, `:403-406` builds it again for a single run | Experiment construction | For a single run preflight against the experiment's encoder. Studies keep their candidate builds. |
| V9 | Classifier section: `two_stage_training.py:221-223` with a placeholder, `:538-541` with the real checkpoint | `TwoStagePlan` | Check search tags (`:240`) once. Keep the re-parse: the input differs. |
| V10 | Same YAML read twice: `filter_data_vlm.py:24` + `vlm_filter.py:161`; `split_dataset.py:75` + `dataset_splitting.py:100`; `sample_training_dataset.py:58` + `dataset_splitting.py:318`; `training_studies.py:44` + `:109` or `stage_configurations.py:152` | Where the document is loaded | Load once, pass the mapping. |
| V11 | Mapping check: `training_studies.py:69-70`, `search_space.py:189-190` | Public entry | Keep both: `StageStudy` and `SearchSpace.from_document` are each public, and `test_stage_study.py:154-158` requires the first. |
| V12 | `class_names`, `batch_size`, paths, detector: `yolo_dataset_creation.py:604-623`, again by `validate_call` at `:453-463` | `DatasetCreationPlan` | Drop `validate_call` on the creator. Direct Python callers then lose these errors (decision D3). |
| V13 | iNaturalist `records.csv` parsed to prove readability (`inaturalist.py:412-415`) and parsed again (`:442-444`) | `download_images` | Check existence only, as `lila.py:155` does. A broken cache is then reported one phase later. |
| V14 | Materialized images are associated twice: `reconcile_filtered_data.py:37-40` and `:42-50` | First check | Replace the second comparison with an explicit column check that keeps the `KeyError` (changes B3, so fix track). |
| V15 | Image existence: `materialize_filtered_data.py:56-60` and `:90` | First pass | Carry the resolved path. |
| V16 | `registered_model_name`: `stage_experiment.py:183`, `experiment_support.py:166-167`, `classifier_champions.py:85-91`, `classifier_training.py:134-136` | Caller | Pass the name as a required argument of publication. The promotion checks guard public entry points; keep them. |

Deliberately kept:

- Output path guards (`stage_configurations.py:120-124`, `two_stage_training.py:327-349`,
  `training_studies.py:219-232`) overlap but cover different scopes and protect data. Recommend keeping.
- Study storage preflight and run (`hyperparameter_search.py:288-301`, `:316, 371-374`): external state that can change in between.
- `dataset_splitting.py` splitter and sampler checks, and `load_split_records`: separate processes reading files from disk.
- Trial results: `StudyObjective.validate` (`hyperparameter_search.py:139-161`, called at `:441`) and `Objective.select_best` (`experiment_results.py:50-61`) compare the same fields. The first fails a new trial at once, the second covers resumed ones.
- Exhaustive `else: raise` branches (`yolo_training.py:422-427`, `classifier_task.py:158-159`), as `AGENTS.md` asks.
- Per-call model output checks: `vlm_filter.py:222-223, 241-261`, `yolo_dataset_creation.py:251-255`, `hyperparameter_search.py:441`.

## 5. Target structure

Diagrams in this section show the state after all phases, with D1-D14 applied. Names of new
classes and modules are placeholders until their phase fixes them.

### 5.1 Packages and layers

```mermaid
flowchart TB
  main["smartrodent.cli<br/>click commands"]
  notebooks([notebooks / Python callers])
  subgraph stems["feature stems: no imports between them"]
    acquisition
    curation
    cropping
    subgraph training["training: framework extension point"]
      method["method<br/>TrainingMethod, TrainingOutcome"]
      t_lightning["lightning"]
      t_ultralytics["ultralytics"]
      t_keras["keras (example of a later framework)"]:::future
    end
    bundle
    evaluation
  end
  subgraph core
    components
    settings["settings (was training_validation)"]
    config_loading
    records
    logging_setup
    transforms
    model_card
    output_paths
  end
  main --> acquisition & curation & cropping & training & bundle
  main --> logging_setup
  notebooks --> evaluation
  t_lightning & t_ultralytics --> method
  t_keras -.-> method
  acquisition & curation & cropping --> records
  acquisition & curation & cropping & t_lightning & t_ultralytics --> config_loading
  acquisition & curation & cropping & t_lightning --> components
  acquisition & curation & cropping & t_lightning & t_ultralytics & evaluation --> settings
  t_lightning & bundle --> transforms & model_card & output_paths
  t_lightning --> logging_setup
  classDef future stroke-dasharray: 5 5
```

Arrows point downwards only. Core imports no stem, and no stem imports a sibling. Inside
`training`, a framework imports only `training.method` and never another framework. A new
framework is a new sub-package; it is enforced as soon as its name is added to the contract (6.1).
Bundle exporters read files that training wrote and import no training code.

### 5.2 Inside the training stem

```mermaid
flowchart TB
  subgraph training["smartrodent.training"]
    method["method: TrainingMethod, TrainingOutcome"]
    subgraph lightning["training.lightning"]
      l_methods["methods: SupConMethod, ClassifierMethod, TwoStageMethod"]
      l_orch["two_stage_training, training_studies"]
      l_search["hyperparameter_search, search_space"]
      l_exp["classifier_training, supcon_training, stage_experiment"]
      l_config["stage_configurations"]
      l_exec["stage_runner, classifier_task, supcon_task, onnx_export, publication"]
      l_blocks["experiment_results, experiment_support, classifier_champions,<br/>encoders, yolo_encoder, metrics, training_optimization, datasets"]
      l_methods --> l_orch & l_exp
      l_orch --> l_exp & l_search
      l_exp --> l_config & l_exec
      l_config & l_exec & l_search --> l_blocks
    end
    subgraph ultralytics["training.ultralytics"]
      u_methods["methods: UltralyticsTrain, UltralyticsTune"] --> u_train["yolo_training"]
    end
    keras["training.keras (later)"]:::future
  end
  l_methods & u_methods --> method
  keras -.-> method
  classDef future stroke-dasharray: 5 5
```

`stage_configurations` no longer imports `stage_runner`, `classifier_task` or `supcon_task` (P4).
`stages.py` is gone (P5); each experiment names its configuration class. `publication` is
`ModelPublication` after U7: it registers the run's files instead of a pickled model.

### 5.3 Classes

```mermaid
classDiagram
  namespace core {
    class ComponentSpec {
      +name
      +parameters
      +resolve(namespace, base)
      +build(namespace, base)
    }
  }
  namespace acquisition {
    class ImageAcquisition
    class ImageDownloader
    class RecordSource {
      <<abstract>>
      +retrieve(name) DataFrame
    }
    class InaturalistSource
    class LilaSource
  }
  namespace curation {
    class CurationStep
    class VLMFilter
    class VLMBackend {
      <<abstract>>
      +generate(images, prompts, schema)
      +close()
    }
    class OllamaBackend
    class VllmBackend
    class DatasetSplitter
    class TrainingDatasetSampler
  }
  namespace cropping {
    class DatasetCreationPlan
    class Detector {
      <<abstract>>
      +detect(image_paths)
    }
    class SpeciesNetDetector
    class DatasetLayout {
      <<abstract>>
    }
    class DetectorLayout
    class ClassifierLayout
  }
  namespace training {
    class TrainingMethod {
      <<abstract>>
      +run() TrainingOutcome
    }
    class TrainingOutcome
  }
  namespace training_lightning {
    class SupConMethod
    class ClassifierMethod
    class TwoStageMethod
    class StageStudy
    class StageExperiment {
      <<abstract>>
      +configuration_type$
      +init(configuration, provenance)
      +run_with_result()
      +promote()
    }
    class SupConExperiment
    class ClassifierExperiment
    class StageConfiguration {
      <<abstract>>
      +objective
      +encoder
      +artifacts()
      +input_files()
    }
    class SupConConfiguration
    class ClassifierConfiguration
    class StageRunner
    class ModelPublication
    class Encoder {
      <<Protocol>>
      +feature_dim
      +forward(images)
    }
    class YoloEncoder
    class ImageDataset
    class MultiViewImageDataset
  }
  namespace training_ultralytics {
    class UltralyticsTrain
    class UltralyticsTune
    class UltralyticsTrainer
    class UltralyticsTask {
      <<Protocol>>
      +data_argument(dataset)
      +epoch_metrics(trainer)
    }
    class DetectTask
    class ClassifyTask
  }
  namespace bundle {
    class BundleExporter {
      <<abstract>>
      +export() Path
    }
    class OnnxBundleExporter
    class UltralyticsBundleExporter
  }


  ImageAcquisition *-- RecordSource
  ImageAcquisition *-- ImageDownloader
  RecordSource <|-- InaturalistSource
  RecordSource <|-- LilaSource

  CurationStep ..> VLMFilter
  CurationStep ..> DatasetSplitter
  CurationStep ..> TrainingDatasetSampler
  VLMFilter *-- VLMBackend
  VLMBackend <|-- OllamaBackend
  VLMBackend <|-- VllmBackend

  DatasetCreationPlan *-- Detector
  DatasetCreationPlan *-- DatasetLayout
  Detector <|-- SpeciesNetDetector
  DatasetLayout <|-- DetectorLayout
  DatasetLayout <|-- ClassifierLayout

  TrainingMethod ..> TrainingOutcome
  TrainingMethod <|-- SupConMethod
  TrainingMethod <|-- ClassifierMethod
  TrainingMethod <|-- TwoStageMethod
  TrainingMethod <|-- UltralyticsTrain
  TrainingMethod <|-- UltralyticsTune

  SupConMethod ..> StageStudy
  ClassifierMethod ..> StageStudy
  StageStudy ..> StageExperiment
  SupConMethod ..> SupConExperiment
  ClassifierMethod ..> ClassifierExperiment
  TwoStageMethod ..> StageExperiment
  StageExperiment <|-- SupConExperiment
  StageExperiment <|-- ClassifierExperiment
  StageExperiment *-- StageConfiguration
  StageExperiment *-- StageRunner
  StageExperiment ..> ModelPublication
  StageConfiguration <|-- SupConConfiguration
  StageConfiguration <|-- ClassifierConfiguration
  StageConfiguration ..> Encoder
  Encoder <|.. YoloEncoder
  ImageDataset <|-- MultiViewImageDataset

  UltralyticsTrain *-- UltralyticsTrainer
  UltralyticsTune *-- UltralyticsTrainer
  UltralyticsTrainer *-- UltralyticsTask
  UltralyticsTask <|.. DetectTask
  UltralyticsTask <|.. ClassifyTask

  BundleExporter <|-- OnnxBundleExporter
  BundleExporter <|-- UltralyticsBundleExporter

  note for ComponentSpec "Builds every abstract point by name:\nRecordSource, VLMBackend, Detector, Encoder,\n(5.4)"
  note for CurationStep "Placeholder: one class per P3 step\n(filter, materialize, reconcile, split, sample, downsample)"
```

The `base.py` protocols are gone: `Filterable` is deleted (P10), `DatasetLoader` becomes
`RecordSource` (U4) and `Configurable` is deleted (U6) (D4). No project hierarchy is
deeper than two levels below its base.

### 5.4 Extension points

Every extension point is resolved the same way (D10):

```mermaid
flowchart LR
  cfg["config: name + parameters"] --> spec[ComponentSpec]
  spec -->|"bare name"| ns["the point's namespace module<br/>(base + built-ins only)"]
  spec -->|"module:attr"| ext["any importable module<br/>(new implementation, no edit here)"]
  ns & ext --> check{"concrete subclass<br/>of the point's base?"}
  check -->|yes| build["build with configured parameters<br/>+ pipeline-supplied arguments"]
  check -->|no| err["ValueError while the config is parsed,<br/>before any output is written"]
```

| Point | Base | Bare names resolve in | Built-ins |
| --- | --- | --- | --- |
| Record source | `acquisition.sources.RecordSource` | `acquisition.sources` | iNaturalist, LILA |
| VLM backend | `curation.vlm_backends.VLMBackend` | `curation.vlm_backends` | Ollama, vLLM |
| Detector | `cropping.detectors.Detector` | `cropping.detectors` | SpeciesNet |
| Training framework and method | `training.method.TrainingMethod` | the command in `cli.py` | Lightning: SupCon, classifier, two-stage. Ultralytics: train, tune |
| Encoder | `training.lightning.encoders.Encoder` | `training.lightning.encoders` | `YoloEncoder` and any factory |
| Bundle exporter | `bundle.base.BundleExporter` | the command in `cli.py` | MLflow classifier, Ultralytics checkpoint |
| Augmentations, optimizers, schedulers, samplers, pruners, metrics | third-party bases | `torchvision`, `torch`, `optuna`, `sklearn` | unchanged |

Adding a framework, for example Keras, takes four steps and changes no existing behaviour:

1. Create the `training.keras` package with `TrainingMethod` subclasses.
2. Add a bundle exporter, if the framework's models are delivered.
3. Name the framework in the import-linter contract (6.1).
4. Add its commands to `cli.py` (5.5).

### 5.5 CLI

`smartrodent/cli.py` is a click module that defines the interface and nothing else. It replaces
the scripts: one group, one command each. A command takes the config path, builds the object from
it, calls it and prints the result.

```python
@click.group()
def cli():
    """SmartRodent pipeline."""


@cli.command("create-dataset")
@click.argument("config", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def create_dataset(config):
    """Create the configured YOLO datasets."""
    # Imported here so that one command does not load every stem (S1).
    from smartrodent.cropping.yolo_dataset_creation import DatasetCreationPlan

    DatasetCreationPlan.from_yaml(config).create()
```

A new command is a new function in this module. Logging setup and config snapshots stay what each
script does today. `click` becomes a declared dependency, and `[project.scripts]` gets
`smartrodent = "smartrodent.cli:cli"`.

| Command | Replaces `scripts/` |
| --- | --- |
| `download` | `download_inaturalist_data`, `download_lila_data` (source in the config, D11) |
| `filter` | `filter_data_vlm` |
| `materialize` | `materialize_filtered_data` |
| `reconcile` | `reconcile_filtered_data` |
| `split` | `split_dataset` |
| `sample` | `sample_training_dataset` |
| `downsample` | `downsample_dataset` |
| `create-dataset` | `create_yolo_dataset` |
| `train-supcon` | `train_supcon` |
| `train-classifier` | `train_classifier` |
| `train-two-stage` | `train_two_stage` |
| `train-yolo` | `train_yolo` |
| `tune-yolo` | `tune_yolo` |
| `export-onnx` | `export_onnx_bundle` |
| `export-ultralytics` | `export_ultralytics_bundle` |

### 5.6 Data hand-over between steps

Steps meet only through files on disk; no stem imports another to pass data.

```mermaid
flowchart LR
  inat[(iNaturalist API)] --> acq
  lila[(LILA buckets)] --> acq
  acq["acquisition<br/>download"] -->|"record trees:<br/>species/records.csv + imgs/"| filt["curation<br/>filter (VLM)"]
  filt -->|"records + answer columns"| mat["curation<br/>materialize"]
  mat -->|"kept/ and rejected/ folders"| human([person sorts folders by hand])
  human --> rec["curation<br/>reconcile"]
  rec -->|"corrected record trees"| split["curation<br/>split"]
  split -->|"split column"| samp["curation<br/>sample / downsample"]
  samp --> crop["cropping<br/>create datasets"]
  crop -->|"detector dataset:<br/>images + box labels"| ult["training.ultralytics"]
  crop -->|"classifier dataset:<br/>class folders of crops"| ult
  crop -->|"classifier dataset"| lig["training.lightning"]
  lig -->|"run artifacts + registry version"| reg[(MLflow)]
  reg --> ob["bundle<br/>OnnxBundleExporter"]
  ult -->|"run folder: best.pt"| ub["bundle<br/>UltralyticsBundleExporter"]
  ob & ub -->|"model.onnx, config.yaml, README.md"| out[(sentinel-rat-ml-pipeline)]
```

The record-tree convention (`<species>/records.csv`, `image_path` relative to the shared root) is
owned by `core.records` (P2). Artifact names (`best_model/`, `best.onnx`, card, `config.yaml`) are
owned by `core.output_paths.RunArtifacts` (P7).

### 5.7 Model publication (D13)

```mermaid
flowchart LR
  run["Lightning stage run"] --> best["best checkpoint selected"]
  best --> art["run artifacts in best_model/:<br/>best.ckpt, best.onnx, config.yaml,<br/>best.model_card.md / .yaml"]
  art --> ver["registry version<br/>source = runs:/&lt;run_id&gt;/best_model<br/>tags: validation, provenance, best_epoch"]
  ver -->|"validated, not a study trial"| alias["alias: champion"]
  alias --> ob["OnnxBundleExporter<br/>reads best.onnx, config.yaml, card"]
  ver --> ob
  art -->|"best.ckpt"| reuse["CheckpointEncoder and reload:<br/>plain-data hyperparameters, bare class names"]
```

No pickled model is logged. A registered version is the run's own `best_model/` folder, so the
registry and the bundle read the same files. Loading a version means loading its checkpoint into
the task class named by the stage. That needs only the current code, not the module path the
model was trained under.

## 6. Phased plan

Every phase keeps config keys, command lines, file layouts and checkpoint hyperparameters, except
where the phase says otherwise: U4 and the D2 change alter configs, and U6 changes command lines.
Module paths change only in U1 and P11. After those phases, MLflow models pickled before them no
longer load (D7); U7 stops pickling models altogether (D13). Each follows `AGENTS.md`: plan and test list approved, tests first,
reviewer afterwards. "Needs" lists what must be merged before it.

For every phase: update the README diagrams and library map when imports or public classes change
(P1-P7, P10, P11, U1-U7), and add each new library module to the `deps` of the DVC stages that run it.
No phase touches `dvc.yaml` `outs`; fix B0 before editing that file for anything else.

| Phase | Change | Tests touched | Needs |
| --- | --- | --- | --- |
| **P0** | Folded into P11: the contracts are written once, against the packages. | none | none |
| **P1** (S1) | Empty `__init__.py`; three scripts import from the modules. Update the README; `dvc.yaml` is unchanged. | `test_script_conventions.py` (patch target at `:227`); new: importing `lila` and `dataset_splitting` loads neither mlflow, ultralytics nor onnxruntime | none; D1 |
| **P2** (S2) | Core `records`: discover, read, anchor and write species record trees. Each caller keeps its present options. Add it to the `deps` of both `create_yolo_*_dataset` stages. | new `test_records.py` (Hypothesis: path round trip, moved bundle); unchanged and green: `test_script_filter_data_vlm`, `_split_dataset`, `_sample_training_dataset`, `_materialize_filtered_data`, `_reconcile_filtered_data`, `test_inaturalist`, `test_lila`, `test_yolo_dataset_creation` | none |
| **P3** (S2, S3, V10, V15) | Move materialize, reconcile, filter, split and downsample logic into curation modules with typed settings; missing keys still raise `KeyError`, unknown keys stay ignored and no value accepted today is rejected (tightening is D2, which also covers the export config). Scripts keep `main(config_path)`. `sample_training_dataset.py` keeps `compute_oversampling` and its source snapshot. Add the new modules to `dvc.yaml` deps. | the five curation `test_script_*`, `test_script_conventions.py:15-108`, `test_dataset_splitting`, `test_vlm_filter` | P2 |
| **P4** (S4, S8 note, V1, V4, V5) | Settings below behaviour: move trainer rules, objective constants and `CheckpointEncoder` down; pass validated objects to tasks; one `tracked_mode` default. | `test_stage_configurations`, `test_classifier_lightning`, `test_classifier_head`, `test_classifier_publication`, `test_supcon_lightning`, `test_epoch_rows`, `classifier_task_test_support.py`; new: a checkpoint written before the change still loads | none |
| **P5** (S5, S2 scripts) | Declare `objective` and `encoder` on the base configuration; experiments share one constructor signature; one lightning function chooses study or single run for the train scripts. | `test_stage_study`, `test_stage_configurations`, `test_two_stage_lightning`, `test_script_train_stages`, `test_training_logging`, `test_classifier_publication` | P4 |
| **P6** (V2, V3, V6, V8, V9, V16) | Build once, pass on. | `test_hyperparameter_search`, `test_stage_study`, `test_two_stage_lightning`, `test_stage_configurations`, `test_classifier_champions`, `test_classifier_publication`, `test_experiment_support` | P5 |
| **P7** (S6) | `RunArtifacts` names the published files; publication, cards and the bundle use it. | `test_onnx_bundle`, `test_classifier_publication`, `test_model_card`, `test_output_path_aliases` | the Ultralytics exporter and U5 (below) |
| **P8** (T1-T6) | Move `bounded_cpu_threads` to `conftest.py`; split the large support file by subject; make the logger list public in `logging_setup` and use it; stop reading private attributes and the private MLflow module where MLflow offers a way. | the modules named in section 3.4, `test_logging_setup` | none |
| **P9** (target "one entry"; **superseded by U6**, D12) | `smartrodent/main.py` with one subcommand per script, each importing its stem only when chosen (otherwise S1 returns); delete the scripts. Changes command lines in `dvc.yaml` and README, and `__main__:compute_oversampling` stops resolving. | all `test_script_*`, `test_training_logging` (runs the scripts) | P1, P3, P5; D5 |
| **P10** (S9) | Delete `Filterable` and `VLMFilter`'s use of it. `Configurable` goes in U6 and `DatasetLoader` in U4 (D4). | `test_base`, `test_vlm_filter` | D4 |
| **P11** (D7) | Move the modules into stem packages (6.1), with no shims. Add `import-linter` (dev extra, pre-commit) with the contracts in 6.1. Update the README, `dvc.yaml` `deps` and every `module:attr` name in configs. | Import lines and patch targets in every test module. New: the import-linter run, part of the test command in `AGENTS.md`. A Lightning checkpoint written before the move still loads. | P1, U1. Do it before P2, so later phases are written in the new layout |

**The Ultralytics exporter** (`planning/plan_ultralytics_bundle_exporter.md`, now uncommitted
in `ultralytics_bundle.py`) fits this mapping. It joins the bundle stem, uses `model_card` and
`transforms` from core, and imports no sibling. Finish it together with U5, before P7, since all
three reshape `onnx_bundle`.

Phases U1-U7 (section 9.6) add the simplification and extension-point work. U6 replaces P9.

**Order of the structural phases:** P1 → U1 → P11 → U7 → P2 → P3 → … → U6. Moving to packages
early means later phases are written in the final layout only once. U7 comes next because P4-P7
change publication and should not be written twice. The CLI (U6) is built last.

**Fix track** (separate, behaviour-changing), in this order:

1. B0.
2. V12 (D3, priority): `YoloDatasetCreator` stops validating its arguments; `DatasetCreationPlan` alone validates (`test_yolo_dataset_creation`).
3. B1 and B2.
4. D6 in reconcile and materialize: allow an empty partition when the materialized one was empty; fail when no deciding column matches the prefix.
5. B3/V14, V13, B4, B6, B8.
6. D2 after P3: curation configs and the export config reject unknown keys.

B5 and B7 are fixed in U4 (D9).

### 6.1 Package layout (P11)

```text
smartrodent/
  cli.py                entry (U6)
  core/                 settings, config_loading, components, logging_setup, transforms,
                        model_card, output_paths, records
  acquisition/          inaturalist, lila, http_session (+ sources, downloader in U4)
  curation/             vlm_filter, vlm_backends (U3), dataset_splitting (+ P3 modules)
  cropping/             yolo_dataset_creation, detectors (U3)
  training/
    method.py           TrainingMethod, TrainingOutcome (U6)
    lightning/          the 21 lightning modules of section 1, flat, + methods (U6)
    ultralytics/        yolo_training, + methods (U6)
    <framework>/        a later framework, e.g. keras (D14)
  bundle/               base (U5), onnx_bundle, ultralytics_bundle
  evaluation/           eval
```

The framework packages share their names with the third-party `lightning` and `ultralytics`.
Absolute imports keep them apart (`import lightning` is always the third-party package), but
relative imports must not be used to reach a framework package. `training.lightning` stays flat
inside: its internal layers (5.2) are enforced by a contract, not by more packages.

Contracts in `pyproject.toml`:

```toml
[tool.importlinter]
root_package = "smartrodent"

[[tool.importlinter.contracts]]
name = "Entry, independent stems, core"
type = "layers"
layers = [
    "cli",
    "acquisition | curation | cropping | training | bundle | evaluation",
    "core",
]

[[tool.importlinter.contracts]]
name = "Training frameworks are independent extensions"
type = "layers"
containers = ["smartrodent.training"]
layers = [
    "lightning | ultralytics",   # a new framework is added here (D14)
    "method",
]

[[tool.importlinter.contracts]]
name = "Lightning internal layers (5.2)"
type = "layers"
containers = ["smartrodent.training.lightning"]
layers = [
    "methods",
    "two_stage_training : training_studies",
    "classifier_training : supcon_training : stage_experiment : hyperparameter_search : search_space",
    "stage_configurations : stage_runner : classifier_task : supcon_task : onnx_export",
    # the building blocks of 5.2 (experiment_results, encoders, ...) as the last layer
]
```

The exact layer lists are fixed in P11. `:` marks siblings that may import each other, and `|`
marks independent ones. The contracts replace S1's exception: `smartrodent/__init__.py` is empty
after P1. Lightning checkpoints survive the move: their encoder specs are plain data
(`classifier_task.py:33` loads them with `weights_only=True`), as long as their bare names still
resolve in the encoder namespace.

## 7. Cross-edges that remain

| Edge | Reason |
| --- | --- |
| entry → `logging_setup` | Logging is set up by entry points only; routing it through a stem would be a pass-through. |
| `dataset_splitting` ⇢ `compute_oversampling` | Configured callable. U6 deletes the script that defines it, so U6 moves it into a curation module and the config names it as `module:attr`. |
| bundle ⇢ training output | Data contract through MLflow and run-folder files (5.6, 5.7); names owned by core after P7. |
| acquisition ⇢ curation ⇢ cropping ⇢ training | Pipeline hand-over through record trees and dataset folders on disk (5.6). |
| `components` ⇢ any `module:attr` | Intended extension point for trusted configuration. |
| `encoders` → `torch...batchnorm._BatchNorm` | torch has no public common BatchNorm base; listing public classes would miss lazy and custom subclasses. Accept it. |
| inside `training.lightning`: `onnx_export` → both tasks | Downward, within one framework. |

## 8. Decisions for you

All decided on 2026-12-04.

| # | Question | Decision |
| --- | --- | --- |
| D1 | P1 removes `from smartrodent import VLMFilter, UltralyticsTrainer, ...`. Acceptable? | **Yes.** |
| D2 | Should curation configs reject unknown keys after P3? | **Yes**, as its own small change after P3 (fix track), with the export config too. |
| D3 | May `YoloDatasetCreator` stop validating its arguments (V12)? | **Remove, with priority.** Creators are not built by hand; runs go through the plan. Second in the fix track, after B0. |
| D4 | Delete the unused protocols in `base.py` (S9)? | **As recommended:** delete `Filterable` (P10). `Configurable` is deleted (U6) and `DatasetLoader` becomes `RecordSource` (U4). |
| D5 | Do P9? | **Settled** by D12: U6 replaces P9. |
| D6 | Empty partitions in reconcile, and "no matching column keeps all rows": keep as specified? | **As recommended:** allow an empty partition when the materialized one was empty; fail when no deciding column matches. Fix track. |
| D7 | Keep the flat module layout (stems enforced by contracts only)? | **No.** Sub-packages wherever they keep the architecture rules (P11, 6.1); breaking pickled models is accepted. `import-linter` enforces the contracts. |
| D8 | Load the model card template once for a two-stage run (V7), ignoring edits made while it trains? | **Keep the re-read.** V7 is dropped from P6. |
| D13 | Stop logging the pickled model to MLflow (`experiment_support.py:170-174`, `serialization_format="pickle"`)? Nothing in the repository loads it: bundles are built from `best.onnx`, `config.yaml` and the card. | **Yes** (U7). Registry versions point at the run's Lightning checkpoint and ONNX file. |
| D14 | Should the training framework be an extension point, rather than two fixed stems? | **Yes.** One `training` stem with a `TrainingMethod` base and one sub-package per framework (`lightning`, `ultralytics`, later e.g. `keras`). |

## 9. Simplification and extension points

Added after review on request. Evidence: `components.py`, the selection code of every stem, all
entry scripts, the uncommitted `ultralytics_bundle.py`, and an import scan of `training_validation`.

### 9.1 `training_validation` stays in core, renamed

The module validates no models, despite its name. It holds pydantic setting types (`Count`, `Seed`,
`PathSetting`, `ClassNames`, `Nonblank`, ...), `parse_settings` and `settings_dict`. Acquisition,
curation, cropping, lightning and ultralytics import it (21 modules), and so do `eval` and
`components`. If it moved into evaluation, every stem would import a sibling stem, which the
target forbids.

- **Rename it to `settings` (U1).** Nothing persisted refers to it: it defines type aliases, two
  TypedDicts (whose instances are plain dicts) and two functions.
- Move its two lightning-only types to their users: `OnnxExportSettings` (only
  `stage_configurations`) and `SharedData` (only `two_stage_training`).

### 9.2 The registry already exists

`ComponentSpec` (`components.py`) is the factory you describe. A config names a class
(`name: SpeciesNetDetector`). It is looked up in a namespace module or imported as `module:attr`,
checked against a base class, and built with the configured parameters. A new implementation needs
no edit to existing code: write `MegaDetector(Detector)` anywhere and configure
`name: mypkg.detectors:MegaDetector`. It already selects detectors, VLM backends, encoders,
augmentations, optimizers, schedulers, Optuna samplers and pruners, and metrics.

**Recommendation (D10): use it for every new extension point; add no decorator registry.** A second
registry would be a second way of naming classes and would need a module-level dict (`AGENTS.md`).
Existing configs and checkpoints already name classes through `ComponentSpec`.

The mechanism is there; what is missing is applying it the same way everywhere:

1. Bases and built-in implementations live in the module that uses them (`Detector`,
   `SpeciesNetDetector` in `yolo_dataset_creation.py:154-315`; backends in `vlm_filter.py`). A bare
   name resolves in that module (`yolo_dataset_creation.py:592-601`, `vlm_filter.py:163-165`), so
   anything the module imports is reachable by name. Rule: **one module per extension point, holding
   the base and the built-ins and nothing else**; bare names resolve there.
2. Three choices are still made by picking a script: acquisition source (one script per source),
   training method (five scripts), and bundle exporter (two near-identical scripts).
3. `ultralytics_task()` (`yolo_training.py:410-427`) and the layout dict
   (`yolo_dataset_creation.py:650`) choose from closed sets: Ultralytics' own tasks and two layouts.
   Keep them as explicit branches.

### 9.3 Extension points

| Point | Today | Target | Implementations |
| --- | --- | --- | --- |
| Detector (cropping) | Protocol and `SpeciesNetDetector` inside the creator's module | `detectors.py`: `Detector` base and `SpeciesNetDetector`; the plan resolves bare names there. `name: SpeciesNetDetector` keeps working (not pickled anywhere) | SpeciesNet; others via `module:attr` |
| VLM backend (curation) | Protocol and both backends in `vlm_filter.py` | `vlm_backends.py`, same rule | Ollama, vLLM |
| Record source (acquisition) | None. `DatasetLoader` has no consumer (S9); one script per source | `RecordSource` base: retrieves one class's records, with `image_url` and `image_file` columns. One `ImageAcquisition` step owns the tree, the snapshot and the download (9.4) | iNaturalist, LILA |
| Training framework (D14) | Two unrelated stems, `lightning` and `ultralytics` | One `training` stem: `training.method` holds the base, and each framework is a sibling sub-package that imports only `training.method` (5.2, 6.1) | Lightning, Ultralytics; later e.g. Keras |
| Training method | Five scripts; `Stage` constants in `stages.py`; Ultralytics separate | `TrainingMethod` base in `training.method`: `run() -> TrainingOutcome` (the paths to report). The method decides between study and single run | Lightning: SupCon, classifier, two-stage. Ultralytics: train, tune |
| Bundle exporter | Two classes; `ultralytics_bundle` imports six helpers from `onnx_bundle`; two scripts that differ in one import | `BundleExporter` base: `export()` is fixed (free directory → collect → manifest → checks → write); only collection differs (MLflow version or checkpoint) | MLflow classifier, Ultralytics checkpoint |
| CLI (entry) | 16 scripts | One click module (5.5) | 15 commands |

`Stage` (`stages.py`) goes as well: `StageExperiment` gets a `configuration_type` class attribute,
and `StageStudy` takes the experiment class. This removes two module-level values and belongs in P5.

### 9.4 Shared capabilities to unify

| # | Capability | Duplicated in | Unified form | Effect |
| --- | --- | --- | --- | --- |
| A1 | Download images into a record tree | `inaturalist.py:303-376, 426-468`; `lila.py:330-384`. Same loop: reuse an existing file, GET it, write it, store `image_path` relative to the shared root, rewrite `records.csv`. They differ in 404 handling, and both write in place | One downloader in acquisition; sources only retrieve records | Fixes B5 and B7 once. Changes behaviour for iNaturalist (D9) |
| A2 | Config snapshot in the output | `inaturalist.py:207` (in the constructor), `lila.py:129-130` (in `from_config`), `train_yolo.py` and `tune_yolo.py` (in the script) | One function in `output_paths`, called by the commands | One snapshot policy everywhere |
| A3 | Bundle export flow | see 9.3 | `BundleExporter` | Cheapest now, while `ultralytics_bundle` is uncommitted |
| A4 | Training script body | the five train and tune scripts: parse, float32 precision, logging, study or single run, print | `TrainingMethod.run()`, called by a click command | Replaces "one lightning function chooses study or single run" in P5 |
| A5 | Construction method name | `from_config`: `InaturalistDataset`, `LilaDataset`, `VLMFilter`, `DatasetSplitter`, `TrainingDatasetSampler`, `UltralyticsTrainer`. `from_yaml`: `DatasetCreationPlan`, `StageConfiguration`, `TwoStageConfiguration`, `StageStudy` | `from_yaml` everywhere | One way to build from a config |

### 9.5 Checked, not worth unifying

- **MLflow settings.** `experiment_support.MlflowConfiguration` and
  `yolo_training.MlflowTrackingConfiguration` share two calls (`set_tracking_uri`,
  `set_experiment`). The rest differs: registry fields on one side, environment variables for
  Ultralytics' callback and separate train and tune experiment names on the other. A shared base
  would save two lines and tie the stems together.
- **Metrics.** `ValidationMetrics` scores configured sklearn functions on class IDs.
  `ClassifyTask.epoch_metrics` reads Ultralytics' validator. Both use sklearn underneath, but their
  inputs and outputs differ.
- **Detector and VLM backend.** Both wrap a model that loads lazily, but their call contracts differ,
  so a common base would be empty.
- **Lightning and Ultralytics training loops.** Ultralytics owns its loop. Only the
  `TrainingMethod` surface is shared.

### 9.6 Added phases

Each phase follows the same rules as section 6.

| Phase | Change | Tests touched | Needs |
| --- | --- | --- | --- |
| **U1** | Rename `training_validation` to `settings`; move `OnnxExportSettings` and `SharedData` to their lightning users. Update the README library map and DVC `deps` | Import lines only | None. Do it before P2-P6 so they use the new name |
| **U2** | `from_yaml` everywhere (A5) | Tests that call `from_config`; `test_base` | None |
| **U3** | `detectors.py` and `vlm_backends.py`; bare names resolve there | `test_yolo_dataset_creation`, `test_vlm_filter`. New: configs naming `SpeciesNetDetector` and `OllamaBackend` still build; a `module:attr` detector builds; a name defined only in the creator module is rejected | P1 |
| **U4** | Acquisition: `RecordSource`, `ImageAcquisition`, shared downloader (A1, A2). Replaces `DatasetLoader` | `test_inaturalist`, `test_lila`. New `test_acquisition`, with a Hypothesis test: for any mix of present, missing and withheld images, `records.csv` lists exactly the files on disk | P2; D9, D11 |
| **U5** | `BundleExporter` base (A3) | `test_onnx_bundle`, the Ultralytics bundle tests | Together with the Ultralytics exporter; before P7 |
| **U6** | The CLI (5.5): `smartrodent/cli.py` with click, `training.method.TrainingMethod` (A4) and the framework `methods` modules. Delete the scripts and `Configurable`; update `dvc.yaml` `cmd` and `deps` and the README. Move `compute_oversampling` into curation, keeping its source snapshot. Replaces P9 | All `test_script_*`, `test_training_logging`, `test_script_conventions` become tests with click's `CliRunner`; `test_base` goes | **Last:** every other phase |
| **U7** (D13) | `ModelPublication` registers a version whose source is the run's `best_model/` folder (checkpoint, ONNX, config, cards) instead of logging a pickled model. Cards become run artifacts; `model_artifact_name` leaves `MlflowConfiguration`. Check the registration call against the installed MLflow. | `test_classifier_publication`, `test_classifier_champions`, `test_experiment_support`, `test_onnx_bundle`. New: no `mlflow.pytorch` model is logged; the version's source lists the checkpoint and the ONNX file; the bundle exports from such a version | P11 |

### 9.7 Decisions

All four were decided on 2026-12-04.

| # | Question | Decision |
| --- | --- | --- |
| D9 | Should iNaturalist skip a permanently missing photo (404 or 410), as LILA does, instead of failing on every rerun? | **Yes** (B5). Every skipped photo is logged. B5 is fixed in U4, not in the fix track. |
| D10 | Is `ComponentSpec` the one registry mechanism (names in configs, `module:attr` for new classes), with no decorator registry? | **Yes.** |
| D11 | How does an acquisition config name its source: keep the `data.inaturalist` and `data.lila` sections, or use a `source: {name, parameters}` block like `detector`? | **`source` block.** The acquisition configs are rewritten in U4. |
| D12 | Should U6 (one entry point) replace P9? | **Yes.** P9 and D5 are superseded. Command lines in `dvc.yaml` change in U6. |

## Outside the requested scope

`dvc.yaml` no longer matches the configs it runs: 8 stages read or write paths (mostly with a
`_srilanka` suffix or numbered variants) that differ from their declared `deps` and `outs`, and the
train stages depend on datasets no stage produces. The download, filter, split and sample stages
also list no library files as dependencies, so library changes do not trigger them.
