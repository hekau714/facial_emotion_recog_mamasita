# Implementation validation — 2026-12-03

Environment: Windows, Python 3.12, PyTorch 2.15.0+cu132, NVIDIA RTX 4060 (8 GB).
See `environment-local.txt` for the installed package snapshot.

## Automated checks

- `python -m pytest -q`: **12 passed**. Tests cover decoded-pixel deduplication,
  conflicting-label exclusion, reproducible partitions, archive/class alignment,
  train-only normalization, manifest/archive integrity checks, finite gradients,
  metric correctness, checkpoint restoration, preservation of existing runs,
  script/notebook model-construction equivalence, and rejecting mismatched test IDs.
- All four notebooks passed nbformat validation and executed with their default
  training-disabled settings. The data notebook retains actual audit figures.
- Both model notebooks also executed with training enabled on tiny smoke subsets.
  Executed smoke copies are under `results/smoke/02_cnn_executed.ipynb` and
  `results/smoke/03_mlp_executed.ipynb`.
- Both standalone training scripts completed one-epoch CUDA smoke runs with at most
  10 samples per class per partition. Checkpoints, metrics, figures, prediction files,
  and embedded-image HTML reports were generated successfully.
- The comparison script verified identical shared test IDs/labels and produced its
  CSV/JSON, comparison charts, and HTML report for the smoke runs.
- `uv pip check`: all 126 installed packages were compatible.
- CLI help and source/notebook syntax checks passed; Git's tracked-file whitespace
  check found no errors.

## Dataset audit

All 53,820 archive rows matched an original image using the saved class and filename.
No dataset download, upscaling pass, or full feature-extraction pass was run.

The decoded-pixel audit retained 27,486 unique, unambiguous face crops after removing
30,018 same-label duplicate copies and excluding 252 images in 44 conflicting-label
groups. The saved split has 19,240 train, 4,123 validation, and 4,123 test images;
3,836 test faces have features for the shared comparison.

Prepared manifest SHA-256:
`8f75d7d2ef0e485bc3524d988eb3f683fb7e3dd33a3e37352b28c2fa82555ceb`

Feature archive SHA-256:
`3e075eca0a378e2d0817be4f04788185e56dd7456828704d227f49cbb5fa9647`

See `results/data/report.html` and `datasets/prepared/audit.json` for the full audit.
The original images and feature archive were preserved.

## Inference and visual checks

Both saved smoke classifiers returned finite five-class probability vectors on an
existing face crop. Reproducing the MLP inference preprocessing on that single crop
gave a maximum absolute blendshape difference of approximately **8.94e-7** from its
supplied archive row. This is a one-sample compatibility check, not proof of the
external archive's complete extraction provenance.

Representative exported dataset, learning-curve, and per-class figures were visually
inspected. A one-epoch curve initially lacked visible points; markers were added so
single-epoch smoke curves are readable too.

## Completed full-data training

Both full-data experiments completed on 2026-12-03 using the configured seed 42,
40-epoch maximum, and eight-epoch validation macro-F1 early-stopping patience.

| Model | Completed epochs | Selected epoch | Best validation macro-F1 | Shared test accuracy | Shared test macro-F1 |
|---|---:|---:|---:|---:|---:|
| CNN | 30 | 22 | 0.6278 | 67.47% | 0.6364 |
| Deep MLP | 14 | 6 | 0.5654 | 61.31% | 0.5736 |

Training-loop time was approximately 514 seconds for the CNN and 22 seconds for the
MLP, excluding initialization and report generation. Both models were evaluated on
the same 3,836 held-out faces. The CNN also scored 66.50% accuracy and macro-F1
0.6310 on its complete 4,123-face test partition. No hyperparameters or checkpoints
were selected using test results.

Full training verification checked that training sources and the feature archive
were unchanged, restored both checkpoints, confirmed the selected validation epochs,
matched test IDs and labels against the saved manifest, and independently recomputed
all scalar classification metrics from saved predictions. The verification artifact
is `results/training_verification.json`.

Both model notebooks and the comparison notebook were refreshed with the actual
saved metrics and inline graphs, without retraining. Portable reports and CSV/JSON
results are saved under `results/cnn`, `results/mlp`, and `results/comparison`.

The MLP was initially evaluated while the CNN was training. Its evaluation was
regenerated after CNN completion so the final classifier timing was measured without
a competing training job. The comparison only describes classifier forward time,
not face detection or the complete webcam pipeline.

Representative final learning curves and overall/per-class comparison charts were
visually inspected. Smoke outputs remain separate from these full experiment results.

## Balancing study validation — 2026-12-04

The four requested steps were completed through seven new full-data runs:
balanced sampling with ordinary cross-entropy for CNN and MLP, a CNN augmentation
ablation, focal-loss variants for both models, and reviewed-training-label variants
for both models. Existing baseline artifacts were preserved.

The expanded suite passed **20 tests**, including sampler probabilities and repeatable
draws, focal-loss equivalence to cross-entropy at gamma zero, finite extreme-logit
gradients, training-only review isolation, validation-only evaluation, and freezing
strategy selection independently of test rankings.

All seven experiments trained and validated before new test evaluation. Choices were
frozen in `results/balancing/selection.json`. Balanced sampling plus ordinary
cross-entropy was selected for both models; the selected CNN retains augmentation.
Shared-test macro-F1 was **0.6614** for CNN and **0.5738** for MLP. CNN fear recall
increased from **34.35% to 45.65%**; MLP macro-F1 was effectively unchanged.
Focal loss and the optional reviewed-label variants did not beat the selected
strategies on validation macro-F1.

The label review inspected 100 training images (50 random, 50 targeted disagreements).
It recorded 25 proposed visible-expression target corrections and four cartoon/stylized
image exclusions for the reviewed variants only. These are single, non-blinded visual
decisions, not independently established ground truth or a dataset-wide noise estimate.

Artifact checks verified all seven new checkpoints against their configurations,
selected validation epochs, source snapshots, and review fingerprints; confirmed
approximately equal sampled training exposure; checked unchanged validation class
counts; and verified new test reports were written after selection was frozen.
All comparisons use the same test IDs and labels, and reported test metrics were
recomputed from saved predictions. Both original baseline checkpoints and the
supplied feature archive retain their original hashes. All **27,486 retained source
images** were decoded and checked against their original pixel hashes.

The fifth notebook executed with the actual results and inline figures, without
retraining. Main comparison, fear precision/recall, training-exposure, and validation
selection figures were visually inspected. Full details are in
`results/balancing/verification.json`, `report.html`, `ablation.csv`, and `per_class.csv`.

This remains a single-seed image-level study on the previously reported test set,
not a new independent or subject-disjoint evaluation. Original baseline notebooks
and reports remain available alongside the balancing study.

## Longer CNN schedule — 2026-12-04

The existing balanced CNN completed **80 full epochs**, with OneCycle stepping once
after each optimizer batch and early stopping disabled. Validation selected epoch
**61**, with macro-F1 **0.6758**, versus **0.6446** for the preserved 40-epoch recipe.

On the same 3,836 shared test faces, the new checkpoint scored **68.75% macro precision**,
**69.76% macro recall**, **0.6914 macro-F1**, and **72.03% accuracy**. The reference
scored 0.6614 macro-F1 and 69.47% accuracy. Fear recall rose from **45.65% to 51.91%**.
On the complete 4,123-face test set, accuracy was 71.33% and macro-F1 was 0.6894.

The automated suite passed **28 tests**. New checks verify batch scheduler ordering,
no scheduler steps during validation, fixed AdamW momentum, completion on a validation
plateau when early stopping is disabled, invalid schedule rejection, and backward
compatibility with recorded balancing plans. A two-epoch CNN GPU smoke run completed
before the full experiment.

All **12,080** recorded optimizer-update learning rates matched an independently
constructed PyTorch reference curve. The initial rate was 8e-5, maximum 2e-3, and last
used rate 8e-9. The selected checkpoint's scheduler counter, full-run counters,
input fingerprints, unchanged reference checkpoint, and validation/test IDs and labels
were verified. The preference was frozen before new test evaluation, and the MLP
checkpoint was unchanged.

The sixth notebook executed with actual results and inline figures, without retraining.
Learning-rate, validation-comparison and test-metric plots were visually inspected.
Artifacts are under `results/schedule_study/`, including `verification.json` and
`lr_verification.json`. The full experiment trained only the current CNN. Architecture,
inputs, balancing, augmentation, targets, unsmoothed CE and weight decay stayed fixed;
label smoothing and other model changes were not run.

This is a comparison of epoch budget plus LR recipe, not a causal separation of the
two changes. It is a single-seed image-level result on the previously reported test set.

## Wider CNN architecture — 2026-12-04

The four-stage **64→128→256→512** CNN completed **80 epochs** and **12,080 updates**
on the RTX 4060 in 27.08 training minutes. It has **5,276,741 parameters**, versus
435,109 in the preserved three-stage CNN. Validation selected epoch **58**, with
macro-F1 **0.6875**, versus **0.6758** for the small 80-epoch model.

On identical 3,836 shared test faces, macro precision was **70.09%**, macro recall
**70.57%**, macro-F1 **0.7017**, and accuracy **73.36%**. The small CNN scored
0.6914 macro-F1. Fear precision improved from 56.29% to 59.85%, while recall fell
from 51.91% to 49.16%; fear F1 remained effectively unchanged (0.5401 versus 0.5398).
The wider full test of 4,123 faces scored macro-F1 0.7013 and accuracy 72.74%.

The automated suite passed **33 tests**, including wide-checkpoint round trips,
legacy small-checkpoint loading, finite gradients through all four stages, invalid
MLP-variant rejection and supplied-model/configuration mismatch rejection. A full
batch-128 GPU profile and two-epoch wide-model smoke run preceded production training.

Study verification confirms identical per-update learning rates and per-epoch
sampled class counts across both 80-epoch runs, unchanged small-CNN and MLP
checkpoints, unchanged manifest/features, unchanged frozen training sources, and
identical validation/test sample IDs and labels. The architecture preference was
frozen before new test evaluation. Saved wide and legacy checkpoints both produced
finite five-class probabilities through the face-crop inference API.

Notebook 07 executed successfully with **15 inline figures and zero error outputs**.
The macro-metric, validation-curve and per-class-recall plots were visually inspected.
Artifacts and verification are under `results/wide_cnn_study/`. Training is available
through `scripts/train_wide_cnn.py` and direct notebook API calls. The supplied feature
extraction pipeline was not rerun, and the MLP was not retrained.

This changes width and depth together, holding the remaining training recipe fixed.
It is a single-seed comparison on the previously reported image-level test partition;
the modest overall gain does not establish statistical significance or a fear-class gain.

## Remaining live validation

The live webcam was not opened or playtested. Total camera latency, robustness to
lighting/pose/framing, and behavior on new people remain unverified. Exact-pixel
deduplication does not remove all near-duplicates, and subject-disjoint evaluation
cannot be established from the available metadata.
