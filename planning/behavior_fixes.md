# Behavior-fix track (B-track), re-evaluated after P1–U6

This is the deferred "fix track" from `planning/architecture_review.md` (B0–B8, V12, D2, D6),
re-checked against the codebase as it stands after P1–P11, TR1–TR2, U1–U6. Two items are already
fixed as a side effect of U4 and are removed below; everything else is still present, just under
new file paths. Nothing in this document has been implemented — it is a plan, re-scoped to the
current tree, for a future TDD pass under the same workflow as every phase so far (plan → red
tests → minimal fix → independent reviewer → human review).

## Already fixed, no longer on this track

| # | Was | Now |
| --- | --- | --- |
| B5 | iNaturalist raised on a permanently-missing (404/410) photo on every rerun, unlike LILA. | Fixed by U4: both sources go through the shared `ImageDownloader`, which skips and logs 404/410 instead of raising (`src/smartrodent/acquisition/downloader.py`). |
| B7 | Downloads were written in place; a run killed mid-write left a truncated file a later run accepted. | Fixed by U4: `ImageDownloader.download()` writes to a `<name>.part` sibling and only `Path.replace()`s it into place on success (same file). |
| V13 | iNaturalist's old `retrieve_records`/`download_images` parsed `records.csv` once to prove it was readable, then parsed it again for the actual images — a needless double parse. | Resolved as a side effect of U4's redesign: `ImageAcquisition.retrieve_records()` now only checks `records_path.is_file()` (no parse at all) and `download_images()` parses the CSV exactly once (`src/smartrodent/acquisition/acquisition.py:69,94`). A broken cache is still reported one phase later, as the original recommendation asked. |

## Open items

Paths below are current (post-U6); the original review's line numbers no longer apply since
every file they pointed at has moved or been deleted.

| # | Severity | Current location | Issue | Status |
| --- | --- | --- | --- | --- |
| B0 | High | `dvc.yaml` (`reconcile_filtered_data` stage's `outs`) | The stage's output is the tree a person sorts by hand (`datasets/stage5_materialized_filtered_data_corrected` or the `_srilanka` path the current config actually uses). It is declared as a plain `outs` without `persist: true`, so DVC removes it before the stage runs — `dvc repro` on reconcile or anything downstream can delete the human decisions. | **Confirmed still present** (no `persist` key anywhere near that stage). `dvc.yaml` changes are never applied directly per this session's standing rule — record the fix (add `persist: true` to that stage's `outs` entry) in `planning/dvc_deps_outstanding.md` alongside the `cmd`/`deps` changes already recorded there for the same stage, so both land in one `dvc.yaml` edit. |
| B1 | High | `src/smartrodent/curation/reconciliation.py:77` | `path.suffix in configuration.allowed_suffixes` is a literal, case-sensitive match. The shipped config lists `.jpg`, `.jpeg`; `.JPG` (LILA keeps source file names in their original case) and `.png` silently vanish from the corrected dataset. | **Confirmed still present**, same logic, moved verbatim from the deleted `scripts/reconcile_filtered_data.py`. |
| B2 | Medium | `src/smartrodent/curation/materialization.py:68-79` | A rerun after flags changed only ever *adds* links for the current partition; it never removes a link that belongs to the other partition now, so an image can sit in both `kept/imgs` and `rejected/imgs` while the CSVs disagree. `dvc repro` removes outputs first (masking this); a direct rerun does not. | **Confirmed still present.** Also found in passing: a stray `print(image_path)` debug statement at line 75 of the same function — not part of the original review, but an easy one-line removal worth doing in the same pass. |
| B3 | Low | `src/smartrodent/curation/reconciliation.py:109-129` | `_validate_associations` compares `(id, photo.id, image_path)` tuples via set difference. A numeric `id`/`photo.id` column with a missing value raises "Association ... has changed" on an untouched tree, because `NaN != NaN` breaks the set comparison; string-typed ids (e.g. LILA's) are unaffected. | **Confirmed still present**, same comparison. The original review's **V14** already names the fix: the tuple-set comparison (lines 121-129) is provably redundant given `corrected` is constructed as a strict subset of `original_records` just above (line 79-81) — replace it with an explicit check that the required columns exist in both frames (keeping the `KeyError` for a genuinely missing column) and drop the tuple comparison entirely, which removes the `NaN` pitfall along with the redundant code. |
| B4 | Medium | `src/smartrodent/curation/vlm_filter.py` (`VLMFilter.filter_data`/`_annotate`); `src/smartrodent/curation/filtering.py` (`filter_records`) | `filter_data` builds the full per-species result dict before `filter_records` writes anything; one backend failure on any species loses the whole run's inference, however many species already succeeded. | **Confirmed still present** — the two-phase "answer everything, then write" shape is unchanged across the U6 move into `curation/filtering.py`. |
| B6 | Low | `src/smartrodent/training/lightning/datasets.py:34,100` (`img_extensions` default) | Default `(".jpg", ".png")` silently skips `.jpeg` and `.JPG` files with no warning. Pipeline-produced crops are `.png`; hand-curated class folders (the usual source of `.jpeg`/`.JPG`) are what this actually affects. | **Confirmed still present**, same default. |
| B8 | Low | `src/smartrodent/training/lightning/stage_experiment.py:188-191` | When no `mlflow` section is configured, the code still calls `git_commit()` unconditionally for `source_tags`, so training requires a Git checkout even with tracking off. The README documents that *cards* record the commit, not that *training* requires one when untracked. | **Confirmed still present.** |

## Smaller fixes bundled with the review (V-items and settled decisions)

| # | Current location | Decision | Status |
| --- | --- | --- | --- |
| V12 | `src/smartrodent/cropping/yolo_dataset_creation.py:274` (`YoloDatasetCreator.__init__`, `@validate_call`) vs. `src/smartrodent/cropping/configuration.py` (`DatasetCreationPlan`, a validated pydantic dataclass) | Settings arriving through `DatasetCreationPlan` are validated twice: once by the dataclass, again by `YoloDatasetCreator`'s own `@validate_call`. **As recommended: drop `@validate_call` on `YoloDatasetCreator.__init__`.** Direct Python callers (outside a `DatasetCreationPlan`) lose that second validation layer — accepted (D3 in the original review, which also ranks this **second in the fix track, right after B0**). | **Confirmed still present** — the decorator is unchanged. |
| V15 | `src/smartrodent/curation/materialization.py:43-46` (`records.anchor(frame, configuration.dataset_root)`, default `strict=True`) and `:76` (`(configuration.dataset_root / image_path).resolve(strict=True)`) | Every image's existence is checked twice: once when `anchor()` resolves the whole frame at construction time, again per row when writing symlinks (the path is relativized back down and re-resolved in between). **As recommended: carry the already-resolved absolute path from the first pass instead of re-deriving and re-checking it in the second.** | **Confirmed still present.** |
| D2 | `src/smartrodent/curation/configuration.py` (`DownsamplingConfiguration`, `MaterializationConfiguration`, `ReconciliationConfiguration`) | Should these reject an unknown key, matching the export configs? **Yes, decided.** | **Half done.** `src/smartrodent/bundle/configuration.py`'s `OnnxBundleConfiguration`/`UltralyticsBundleConfiguration` already call a shared `_reject_unknown_keys` helper (done before this session). The three curation configs still explicitly document "an unknown key stays ignored" and do not call it — this is the only remaining scope. |
| D6 | `src/smartrodent/curation/reconciliation.py:84-85` (`if corrected.empty: raise ValueError(f"Nothing {subdir}")`); `src/smartrodent/curation/materialization.py:48-66` (`deciding_cols` empty → `rejected = pd.Series(False, ...)`, i.e. an unmatched prefix silently keeps every row) | Two related defaults, **as recommended**: reconcile should allow an empty corrected partition *only* when the corresponding materialized partition was itself empty (today it always raises); materialize should *fail* when no column matches the configured `deciding_column_name_start` prefix, instead of silently treating "no matching column" as "keep everything" (today's silent default is exactly the kind of thing AGENTS.md's "handle edge cases explicitly" warns against). | **Confirmed still present**, both halves. |

## Suggested grouping for implementation

These don't depend on each other except where noted, so they can be split into small, independent
TDD passes rather than one large one:

1. **Reconciliation correctness** (B1, B3, D6's reconcile half) — all in `curation/reconciliation.py`,
   natural to fix together; tests in `tests/test_script_reconcile_filtered_data.py`.
2. **Materialization correctness** (B2, D6's materialize half, V15, the stray `print`) — all in
   `curation/materialization.py`; tests in `tests/test_script_materialize_filtered_data.py`.
3. **Curation config strictness** (D2) — `curation/configuration.py`'s three classes; touches
   `tests/test_script_materialize_filtered_data.py`, `tests/test_script_reconcile_filtered_data.py`,
   `tests/test_script_downsample_dataset.py` (new "unknown key rejected" cases in each).
4. **VLM filter partial-failure tolerance** (B4) — `curation/vlm_filter.py` and/or
   `curation/filtering.py`, the largest design decision on this list (per-species write-as-you-go
   vs. some other resumability scheme — worth a specification check with the human before
   committing to an approach, since the review doesn't prescribe one). Tests in
   `tests/test_vlm_filter.py`, `tests/test_script_filter_data_vlm.py`.
5. **Dataset image-extension coverage** (B6) — `training/lightning/datasets.py`'s default
   `img_extensions`; tests in `tests/test_datasets.py`.
6. **Training without tracking** (B8) — `training/lightning/stage_experiment.py`; tests in
   `tests/test_mlops.py` or a new focused test.
7. **Detector double-validation** (V12) — `cropping/yolo_dataset_creation.py`; tests in
   `tests/test_yolo_dataset_creation.py`.
8. **`dvc.yaml` persistence** (B0) — not implementable here (standing rule); add to
   `planning/dvc_deps_outstanding.md`'s consolidated list for the human to apply alongside the
   already-recorded `cmd`/`deps` changes for the same stage.

Groups 1–3 and 5–7 are small and independent of each other; group 4 is the one worth a specific
go/no-go/approach conversation before starting, since "don't lose completed inference on one
backend failure" has more than one reasonable design (write per-species as each completes, retry
with backoff, checkpoint-and-resume, etc.) and the architecture review doesn't pick one.

The original review's own decisions (D3) explicitly order two of these: B0 first, then V12/D3
("second in the fix track, after B0"). That ordering concerns the `dvc.yaml`-only item (group 8,
not implementable here) and group 7; it does not constrain groups 1-3/5/6 relative to each other.
