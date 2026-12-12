# Ultralytics bundle exporter

**Status: in implementation.** Amended during the build: Lightning bundles keep exactly today's behaviour.

## Context

`scripts/export_onnx_bundle.py` builds `sentinel-rat-ml-pipeline` bundles only for Lightning classifiers registered in MLflow. The bundle for the Ultralytics classifier `full_data_classifier_m_224` was assembled by hand. Later Ultralytics models, starting with the nano detector, would need the same steps again.

Goal: one command that turns an Ultralytics checkpoint `best.pt` (classify or detect) into a bundle: `model.onnx`, `config.yaml`, `README.md`.

## Decisions

- **Input is `best.pt`.** The exporter does the ONNX export itself, because a run does not always have a `.onnx` file. (Ultralytics exports ONNX with `YOLO("best.pt").export(format="onnx")` or `yolo export model=best.pt format=onnx`; `scripts/train_yolo.py` does it after training with `export_kwargs.format: onnx`.)
- **The model card is generated** from a model card template with `smartrodent.model_card`. The narrative fields are filled in by hand or by an agent.
- **Branch:** `supcon-modifications`. No splitting into slices; the human merges.

## Facts the design relies on

- The export's ONNX metadata carries `task`, `imgsz` and `names`.
- Its `description` metadata contains the local training data path, including the user name.
- Classify exports end in a softmax, `[batch, C]`. Their preprocessing is `Resize [S]`, `CenterCrop [S]`, `PILToTensor`, `ToDtype float32 scale`; on three image shapes the hand-built bundle matched `best.pt`.
- YOLO26 detectors are exported NMS-free (`nms=False`; Ultralytics 8.4.211 does not do this by default). These exports give `[batch, 300, 6]` rows in pixels of the input. The service takes them with `output.box_coordinates: input_pixels`.

## Design

- **Configuration**, one YAML file:

  ```yaml
  checkpoint: runs/<run>/weights/best.pt
  model_card_template: <YAML template with the narrative filled in>
  output_directory: bundles/<name>      # new or empty
  info: {name: rat-detector, version: "0.1", description: Rodent detector}
  taxonomy: {...}                       # classify only, same form as export_onnx_bundle_*.yaml
  ```

- **Export:** from a copy of the checkpoint in a temporary directory, so nothing in the run folder is written or overwritten. Format ONNX, at the checkpoint's training image size; detectors with `nms=False`; Ultralytics picks the opset.
- **Role** comes from the model's task: `classify` gives a classifier, `detect` a detector. Anything else is an error.
- **Classifier:** `classes` is the taxonomy in output order (`order_classes`). The image size must be square. Preprocessing as above.
- **Detector:** `classes` are the labels in output order and must be unique; a `taxonomy` key is an error. The output must be `[batch, K, 6]`. The manifest declares `box_coordinates: input_pixels`; preprocessing is `Resize [H, W]`, `PILToTensor`, `ToDtype float32 scale`.
- **Model card:** the template is read with `load_training_template`. The exporter fills `model` (name, version, base model, task), `classes`, `validation` (epoch and metrics stored in the checkpoint; a finished run stores epoch -1, then the single training-history row matching the stored metrics gives the epoch, and without a single match it stays empty) and `provenance` (checkpoint name, SHA-256, epoch). Narrative sections stay as written; the template file is not changed. The card is rendered with `render_model_card`, preceded by Hugging Face front matter (`library_name: onnx`, `pipeline_tag` by role, `license` from the template). A card with an unfilled narrative field fails the export. The templates set `license: agpl-3.0`.
- **Templates:** two new templates for Ultralytics bundles, classifier and detector, each with `license` and `out_of_scope`. `configs/model_card_template.yaml` belongs to Lightning training and is not changed.
- **Privacy:** the bundle's `description` metadata is replaced by `info.description`. The export fails if any other metadata value or the card still holds a local absolute path. The repository origin and branch stored in the checkpoint are never copied.
- **All checks run before anything is written** to the output directory and raise `OnnxBundleError`.

## Code

The exporters share only what reads a graph and describes it. Lightning bundles behave exactly as before; the new checks live in the Ultralytics exporter.

- `src/smartrodent/onnx_bundle.py`: `require_free_directory`, `read_names`, `describe_graph` and `describe_transforms` become public functions used by both exporters. No behaviour change.
- `src/smartrodent/model_card.py`: `write_training_card` is split into `fill_training_card` (returns the filled card, writes nothing) and the writing. Training keeps calling `write_training_card`; the Ultralytics exporter calls `fill_training_card`.
- `src/smartrodent/ultralytics_bundle.py` (new): `UltralyticsBundleExporter`: copy and export the checkpoint, replace `description`, take the role from the task, check the output shape, build classes and preprocessing, fill the card from the checkpoint, add the front matter, refuse local absolute paths, write the three files.
- `scripts/export_ultralytics_bundle.py` (new): positional configuration file, like `export_onnx_bundle.py`.
- `configs/export_ultralytics_bundle.yaml` (new): the 20-class classifier as the example.
- `configs/model_card_template_ultralytics_*.yaml` (new): as above.
- `README.md`: a short section next to the existing exporter's.

No new dependencies and no dependency on the service's package.

## Test list

Checkpoints are untrained nano models built from Ultralytics' model YAML files: no training and no downloads. New file `tests/test_ultralytics_bundle.py`.

1. A classify checkpoint gives a bundle of exactly three files.
2. A classifier's classes follow the output order and its manifest describes the graph.
3. The classifier preprocessing gives the same tensor as Ultralytics' `classify_transforms`, for any image size. *Hypothesis*
4. A detect checkpoint gives a detector manifest: labels in output order, `box_coordinates: input_pixels`, resize to the image size.
5. ONNX Runtime on the bundled model matches the checkpoint's outputs.
6. The run folder is unchanged, with and without an existing `best.onnx` in it.
7. The card holds the filled model, class, validation and provenance fields and the template's narrative; the template file is unchanged.
8. A template with an unfilled narrative field or a missing section fails.
9. The `description` metadata is replaced; no local path remains in the model or the card.
10. Another metadata value or a card field holding a local absolute path fails the export; URLs do not. *Hypothesis*
11. A classifier without a taxonomy, or with one that does not match the model's labels, fails.
12. A detector with a taxonomy, or with duplicate labels, fails.
13. A detect output that is not `[batch, K, 6]` fails and the message says an end-to-end model is needed.
14. An unsupported task, or a non-square image size for a classifier, fails.
15. A missing checkpoint or template, or a non-empty output directory, fails.
16. Every failure leaves the output directory unwritten.
17. The script writes the bundle its configuration describes.

The existing tests in `tests/test_onnx_bundle.py` stay unchanged and pass.

## Steps

Following this repository's `AGENTS.md`: the main agent writes tests and code itself, then the reviewer subagent reviews.

1. Tests 1-17, red for the missing code.
2. Make the shared functions of `onnx_bundle.py` public and split `write_training_card`; the existing tests stay green.
3. Implement the exporter, script, configs and README section.
4. Full test suite once, then review.
5. Check against the service (manual, no code in either repo): export the 20-class classifier and compare with the hand-built bundle and with `best.pt`; export the detector `full_data_detector_m_with_recommended_defaults` and load it with `OnnxDetector`.

## Limitations

- The detector's preprocessing stretches the image to the input size, while Ultralytics letterboxes. Boxes stay correct; the effect on accuracy is not measured.
- Only end-to-end detect models are accepted.
