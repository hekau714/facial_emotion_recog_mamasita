# Facial expression recognition: CNN and deep MLP

Five classes: **angry, fear, happy, sad, surprised**. The primary implementation is a
PyTorch CNN trained on 48×48 grayscale face crops. A deep MLP trained on the existing
MediaPipe features provides a comparison. Both learned classifiers use deep learning.

Latest completed CNN experiment (2026-12-04): the wider **64→128→256→512** CNN
completed 80 epochs and reached **0.7017 macro-F1**, **70.09% macro precision**, and
**70.57% macro recall** on the 3,836 shared test faces. Validation selected epoch 58.
The small CNN with the same 80-epoch recipe scored 0.6914 macro-F1. Fear recall fell
from 51.91% to 49.16%, despite improved overall metrics. See
[the architecture study](results/wide_cnn_study/README.md), its
[standalone report](results/wide_cnn_study/report.html), and
`notebooks/07_wider_cnn.ipynb`. Earlier results are preserved below.

## Included trained models

The repository includes these three selected checkpoints, ready for inference after
installing the dependencies. Dataset images and the feature archive are not required
for CNN webcam inference. The MLP extracts its features from each live face crop.

| Model | Included checkpoint | Shared-test macro-F1 |
|---|---|---:|
| Smaller CNN, 32→64→128 | `results/schedule_study/cnn_onecycle80/best.pt` | 0.6914 |
| Bigger CNN, 64→128→256→512 | `results/wide_cnn_study/cnn_wide_onecycle80/best.pt` | 0.7017 |
| Balanced deep MLP | `results/balancing/mlp_balanced_ce/best.pt` | 0.5738 |

Both CNNs completed 80 epochs. Checkpoints contain the architecture configuration,
class order and preprocessing metadata; the MLP also includes training-fitted feature
normalization. [The model catalog](results/model_catalog.json) records SHA-256 hashes,
file sizes and shared-test metrics. Other experiment weights remain local.

The supplied `datasets/features.npz` is reused. **Training and notebooks never call the
download, upscaling, or feature-extraction scripts.** The original images are still required
for CNN training. `pythonchik/` contains the teammate's original pipeline, preserved as-is.

## Setup (PowerShell, from the repository root)

Python 3.12 or later is required. If `.venv` does not already exist:

```powershell
uv venv --python 3.12
```

Install the project and notebook, webcam, and test dependencies:

```powershell
uv pip install --python .venv\Scripts\python.exe --torch-backend=auto -e ".[notebooks,camera,dev]"
```

`--torch-backend=auto` selects a PyTorch backend for the installed driver. For a CPU-only
installation, use `--torch-backend=cpu` instead. The project itself does not require CUDA.

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

The implementation was checked locally with Python 3.12, PyTorch 2.15.0+cu132, and an
RTX 4060. The declared dependency ranges permit other compatible versions; an actual
environment snapshot is saved in `environment-local.txt`, and each run records its device
and key library versions. Seeded results are not guaranteed bit-identical across hardware.

## Data and saved split

Default inputs:

```text
datasets/features.npz
datasets/samithsachidanandan/human-face-emotions/versions/2/Data/
    Angry/  Fear/  Happy/  Sad/  Suprise/
```

The feature archive must contain `blendshapes (N,52)`, `landmarks (N,478,3)`, `y`, `paths`,
and `classes`. The loader validates labels and the selected numeric inputs. Windows and
POSIX paths are matched to local originals using class and filename. `Suprise` is mapped
to `surprised`; output class order is always `angry, fear, happy, sad, surprised`.

Prepare once, or use notebook 01:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_data.py
```

This **does not extract features**. It decodes eligible 48×48 PNGs, hashes grayscale pixels,
removes exact duplicate copies, excludes every copy in a conflicting-label group, and saves
a seeded, stratified 70% train / 15% validation / 15% test split. A copy with existing features
is preferred when choosing among same-label duplicates. All raw images and features remain
unchanged. Excluded files and reasons are recorded in `datasets/prepared/excluded.csv`.

The current local audit found:

| Item | Count |
|---|---:|
| Supplied feature rows, all matched to originals | 53,820 |
| Eligible decoded 48×48 crops | 57,756 |
| Same-label duplicate copies removed | 30,018 |
| Images excluded from 44 conflicting-label pixel groups | 252 |
| Retained unique faces | 27,486 |
| Train images / with features | 19,240 / 17,885 |
| Validation images / with features | 4,123 / 3,833 |
| Test images / with features | 4,123 / 3,836 |

Decoded-pixel deduplication finds identical images even when their PNG encodings differ.
These figures describe this supplied dataset, not arbitrary replacements. Audit metadata and
source fingerprints are saved with the manifest. Changing a manifest or feature file causes
an integrity error rather than silently mixing experiment versions.

Data graphs and an HTML audit are available in `results/data/`. Open
[`results/data/report.html`](results/data/report.html) in a browser for a portable report.

## Completed training run (2026-12-03)

Both models have now completed full-data training on the saved split. On the identical
3,836 shared held-out test faces:

| Model | Test accuracy | Test macro-F1 | Best validation macro-F1 | Selected epoch / completed epochs |
|---|---:|---:|---:|---:|
| CNN | 67.47% | 0.6364 | 0.6278 | 22 / 30 |
| Deep MLP (blendshapes) | 61.31% | 0.5736 | 0.5654 | 6 / 14 |

Both runs stopped using the configured eight-epoch validation patience. The CNN's full
4,123-image test set scored 66.50% accuracy and macro-F1 0.6310. These are single-seed,
image-level split results, not subject-disjoint or live-camera performance estimates.

Open [`results/comparison/report.html`](results/comparison/report.html) for graphs and
[`results/README.md`](results/README.md) for the result summary and per-class F1.
The model and comparison notebooks contain executed result outputs. Leave
`RUN_TRAINING=False` to inspect them without retraining. The trained checkpoints are
`results/cnn/best.pt` and `results/mlp/best.pt` (locally saved, ignored by Git).

## Script workflow

Run these in order after preparation:

```powershell
.\.venv\Scripts\python.exe scripts\train_cnn.py
.\.venv\Scripts\python.exe scripts\train_mlp.py
.\.venv\Scripts\python.exe scripts\compare_models.py
```

Defaults: up to 40 epochs, batch size 128, AdamW at 0.001, weight decay 0.0001, and early
stopping after 8 epochs without a validation macro-F1 improvement. The best checkpoint is
selected by validation macro-F1, and a scheduler reduces learning rate on a plateau. Test data
is evaluated only after checkpoint selection. Loss weights are fitted from training labels.

The CNN uses three stages with two convolutions each (32 → 64 → 128 channels), batch
normalization, ReLU, max pooling, and dropout. A 3×3 adaptive pooling grid preserves coarse
facial layout before the dense head. Inputs are normalized to [-1,1]. Small rotations,
translations, horizontal flips, and contrast changes apply only to training images.

The wider architecture study uses four stages, **64 → 128 → 256 → 512**, and
5,276,741 parameters. `scripts/train_wide_cnn.py` reproduces the preserved small CNN's
80-epoch OneCycle configuration with only `cnn_variant` and the output directory changed.
Its notebook is `notebooks/07_wider_cnn.ipynb`; artifacts are saved separately under
`results/wide_cnn_study/`. This wrapper requires the completed schedule-study reference.
The general training CLI also accepts `--cnn-variant wide` for independent experiments.

```powershell
.\.venv\Scripts\python.exe scripts\train_wide_cnn.py
```

The MLP defaults to 52 blendshapes → 128 → 64 → 32 → 5 logits, with layer normalization,
ReLU, and dropout. Feature means and scales are fitted **only on its training rows** and
stored in the checkpoint. No SVM, logistic-regression, or other classical classifier is trained.
Scikit-learn is used only for splitting and metrics.

Optional feature ablations and custom runs:

```powershell
.\.venv\Scripts\python.exe scripts\train_mlp.py --feature-mode combined --output results/mlp_combined
.\.venv\Scripts\python.exe scripts\train_cnn.py --epochs 60 --learning-rate 0.0005 --output results/cnn_second
```

Do not choose a second run using test scores. Make model and hyperparameter choices from
validation results before final testing. Existing run checkpoints/history are never overwritten;
choose another `--output` for a new experiment. Windows defaults to `--workers 0`, which also
works in notebooks. `--device cpu` forces CPU execution.

Recreate a report from a checkpoint without training:

```powershell
.\.venv\Scripts\python.exe -m facial_emotion_recog_mamasita evaluate results/cnn
```

Use `--prepared`, `--features`, and `--raw-root` to relocate inputs, preserving their contents.
See `python -m facial_emotion_recog_mamasita --help` for all commands.

## Notebook workflow

Launch Jupyter using the project environment:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab notebooks
```

Select the project's `.venv` Python kernel, then use:

1. `notebooks/01_data_and_features.ipynb`: inspect the archive, prepare/reuse the split, display the audit.
2. `notebooks/02_cnn_experiment.ipynb`: inspect the CNN, configure training, and display metrics and graphs.
3. `notebooks/03_mlp_experiment.ipynb`: train/evaluate the deep MLP using saved features.
4. `notebooks/04_model_comparison.ipynb`: verify identical held-out faces and compare the results.
5. `notebooks/05_class_balancing.ipynb`: sampling, augmentation ablation, focal loss,
   training-label review, and the validation-selected model comparison.
6. `notebooks/06_longer_cnn_schedule.ipynb`: the current CNN with a complete 80-epoch
   OneCycle schedule, compared with the preserved 40-epoch balanced CNN.

Model notebooks default to `RUN_TRAINING = False`. Set it to `True` to train, then execute
the cells in order. This prevents opening/running a notebook from unexpectedly starting a long
training job. If scripts already trained a model, leave it `False` and display the saved results.
The notebooks call the shared Python API directly, with explicit configuration and model
construction; they do not launch training scripts as subprocesses.

Architecture and optimization code lives in `src/facial_emotion_recog_mamasita/`, shared by
both entry points. Notebook source text can be regenerated with `scripts/build_notebooks.py`;
that command replaces notebook files and clears their outputs, so do not use it to preserve
manual notebook edits. Save notebooks after running to retain their inline figures.

## Balancing study

The study is complete. Balanced sampling with ordinary cross-entropy was selected
for both families, retaining CNN augmentation. On the 3,836 shared test faces, CNN
macro-F1 improved from **0.6364 to 0.6614** and fear recall from **34.35% to 45.65%**.
MLP test macro-F1 was effectively unchanged (**0.5736 to 0.5738**). Focal loss and
the reviewed-label variants did not beat plain balanced sampling on validation.
See [`results/balancing/README.md`](results/balancing/README.md),
[`the full report`](results/balancing/report.html), and the executed fifth notebook.

The original runs already use inverse-frequency cross-entropy weights. The balancing
study preserves those baselines and compares seven new runs:

| Variant | CNN | MLP |
|---|---|---|
| Balanced sampler + ordinary cross-entropy | Mild augmentation | Saved feature rows |
| Balanced sampler + cross-entropy, no augmentation | Augmentation ablation | Not applicable |
| Balanced sampler + focal loss, gamma=2 | Mild augmentation | Saved feature rows |
| Balanced sampler + cross-entropy, reviewed training labels | Mild augmentation | Saved feature rows |

Balanced sampling draws with replacement, uses inverse class frequency per example,
and preserves epoch length. Class exposure is approximately equal in expectation;
individual batches are not forced to have exact counts. The existing class loss weights
are disabled in these runs. Validation/test data and distributions remain unchanged.

The label review covers 100 training images: 10 random and 10 targeted disagreement
candidates per class. The recorded single-reviewer visible-expression decisions propose
25 training-label corrections and exclude four stylized/cartoon faces from a separate
photographic-face training variant. Ambiguous cases are retained. These decisions are
not independent annotation ground truth, and the targeted sample is not a label-noise
prevalence estimate. All original image files, feature labels, and manifest labels remain
intact; `decisions.csv` changes only training copies in the reviewed-label variants.

```powershell
.\.venv\Scripts\python.exe scripts\review_training_labels.py
.\.venv\Scripts\python.exe scripts\run_balancing_experiments.py
```

The first command regenerates review candidates/contact sheets; the explicit reviewed
decisions are retained in `results/balancing/label_review/decisions.csv`. The second uses
the fixed plan, reuses completed runs, trains remaining experiments, evaluates validation,
freezes selections, then evaluates new test predictions and generates all reports.
Existing original baseline artifacts are not replaced.

Individual runs can also use the shared CLI:

```powershell
.\.venv\Scripts\python.exe scripts\train_cnn.py --sampling balanced --no-class-weights --validation-only --output results/custom_balanced_cnn
.\.venv\Scripts\python.exe scripts\train_mlp.py --sampling balanced --no-class-weights --loss focal --focal-gamma 2 --validation-only --output results/custom_focal_mlp
```

Study artifacts are in `results/balancing/`: `plan.json`, `selection.json`,
`ablation.csv`, `per_class.csv`, `summary.json`, `report.html`, and the run directories.
The selected model comparison is in `selected_comparison/`. Precision/recall charts,
fear-specific charts, observed training exposure, and loss curves are also saved.
Each checkpoint stores the training-review fingerprint where applicable.

The original test set was already reported for the baseline models. Strategy selection
for this study uses validation only; it does not create a new independent test dataset.
All experiments use seed 42, so small differences should not be treated as statistically
established improvements. Opening the fifth notebook displays saved results without
starting another study by default. Regenerate that notebook alone with
`scripts/build_balancing_notebook.py`.

## Longer CNN schedule: one experiment at a time

Completed: validation selected epoch 61 from all 80 epochs. Shared-test macro-F1
improved from **0.6614 to 0.6914**, and fear recall from **45.65% to 51.91%**.
See [the report](results/schedule_study/report.html) and
[result summary](results/schedule_study/README.md). Label smoothing remains separate.

The first follow-up recipe trains the existing balanced CNN from a fresh seed-42
initialization for **80 complete epochs** with OneCycleLR. It uses a maximum rate
of 0.002, 30% warm-up (24 epochs), cosine decay, initial division factor 25, and
final division factor 10,000. AdamW momentum remains fixed, and early stopping
is disabled so the cycle can complete. The best checkpoint still uses validation
macro-F1.

The CNN architecture, original 48×48 inputs, sampler, batch size 128, mild augmentation,
original targets, unsmoothed cross-entropy and weight decay 0.0001 stay fixed.
Label smoothing, larger networks and pretrained backbones are separate future steps.
This comparison changes both the epoch budget and learning-rate recipe, so any gain
cannot be attributed to longer training alone.

```powershell
.\.venv\Scripts\python.exe scripts\train_cnn_80.py
```

The dedicated script records its plan, trains only this CNN, freezes the validation-based
preference against the preserved 40-epoch balanced CNN, and then generates test reports.
Completed results are reused. Partial runs are not silently restarted over existing
checkpoints/history. Results live under `results/schedule_study/`; the new checkpoint
is `cnn_onecycle80/best.pt`. See `notebooks/06_longer_cnn_schedule.ipynb` for direct
training API cells and the saved figures.

The general CLI also supports `--scheduler onecycle --max-learning-rate 0.002
--no-early-stopping`. OneCycle steps after each optimizer batch; validation never
advances it. `lr_schedule.csv` records every actual update, `learning_rate.png` plots
the curve, and checkpoint/summary metadata records optimizer and scheduler step counts.
The default CLI scheduler remains the original validation-driven plateau scheduler.

## Metrics, figures, and reports

Each completed training run writes:

```text
results/cnn/                         # or results/mlp/
    best.pt                         # weights, class mapping, preprocessing, source fingerprints
    config.json
    environment.json
    architecture.txt
    training_summary.json
    history.csv
    learning_curves.png              # train/validation loss, accuracy, macro-F1
    metrics_test_shared.json
    classification_report_test_shared.json
    per_class_test_shared.csv
    predictions_test_shared.csv
    predictions_test_shared.npz
    test_shared_*.png                # confusion matrices, per-class scores, ROC/PR,
                                    # confidence distribution, prediction examples
    report.html                     # standalone report with embedded figures
```

The CNN also writes the equivalent `test_full` artifacts. Metrics include accuracy, balanced
accuracy, macro-F1, weighted-F1, cross-entropy, macro one-vs-rest ROC-AUC, and per-class
precision/recall/F1/support. Training and validation loss curves use the same training-derived
class weights; reported test cross-entropy is unweighted.

The comparison saves CSV/JSON tables, overall/per-class charts, and a portable HTML report
in `results/comparison/`. No slides are needed. Notebook outputs show the same PNG figures.
Reports and figures appear after the corresponding experiment runs; no model performance
numbers are fabricated before training.

Fair-comparison rules:

- Both models are compared on **the identical 3,836 shared held-out faces** in the current full split.
- The CNN additionally reports all 4,123 test faces, including those without saved features.
- The CNN can train on extra faces without features. This compares the implemented pipelines,
  rather than isolating architecture effects at a matched training-set size.
- Saved sample IDs, labels, manifest hash, and feature-archive hash must agree before comparison.
- Latency is batch-size-one **classifier forward time only**. It excludes detection, transfers,
  preprocessing, and MediaPipe feature extraction, and is not total webcam latency. Timing charts
  are omitted when devices differ.

## Webcam detection and recognition

After setup, use one of the included checkpoints:

```powershell
.\.venv\Scripts\python.exe scripts\webcam.py results/schedule_study/cnn_onecycle80/best.pt
.\.venv\Scripts\python.exe scripts\webcam.py results/wide_cnn_study/cnn_wide_onecycle80/best.pt
.\.venv\Scripts\python.exe scripts\webcam.py results/balancing/mlp_balanced_ce/best.pt
```

MediaPipe's pretrained neural Face Landmarker locates a face. The CNN classifies its crop;
the MLP reuses the teammate's border/upscaling and landmark-normalization rules on a live
crop. Predictions are smoothed. “No face”, “Uncertain”, and extraction failure are UI states,
not additional learned classes. Press Q or Esc to quit. `--camera 1` selects another camera.

The webcam code is provided, but live-camera behavior and end-to-end latency require a real
playtest. The external archive does not record the extractor model version or blendshape names;
use the same `face_landmarker.task` and extractor ordering as the teammate. Webcam lighting,
pose, crop framing, and resolution can differ from the dataset and need separate evaluation.

## Validation and short smoke checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\train_cnn.py --epochs 1 --max-per-class 10 --batch-size 16 --output results/smoke/cnn
.\.venv\Scripts\python.exe scripts\train_mlp.py --epochs 1 --max-per-class 10 --batch-size 16 --output results/smoke/mlp
.\.venv\Scripts\python.exe scripts\compare_models.py --cnn results/smoke/cnn --mlp results/smoke/mlp --output results/smoke/comparison
```

Smoke reports are explicitly marked and excluded from version control. Their scores are
software validation, **not final project performance**. Full training is a separate action.
Feature archives, prepared manifests, virtual environments, caches and other experiment
weights are ignored by Git. The three selected checkpoints listed above are explicitly
included alongside the source, executed notebooks and report figures.

## Limits to state in the project report

- Exact-pixel deduplication does not catch every near-duplicate.
- No subject IDs are available, so the split is not guaranteed person-disjoint.
- The five-class dataset contains no neutral class. Low softmax scores are not a validated
  neutral detector, and softmax scores are not calibrated probabilities of internal emotion.
- These models classify visible facial-expression labels. Results on held-out dataset crops
  do not establish reliability across people, lighting conditions, or real-world camera scenes.

Implementation references:
[PyTorch cross-entropy](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html),
[PyTorch state-dict serialization](https://docs.pytorch.org/docs/stable/notes/serialization.html),
[scikit-learn evaluation and splits](https://scikit-learn.org/stable/modules/cross_validation.html),
[MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python),
[uv and PyTorch backends](https://docs.astral.sh/uv/guides/integration/pytorch/).

Dataset: [Human Face Emotions by samithsachidanandan](https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions).
