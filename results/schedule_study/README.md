# Current CNN: longer OneCycle training — 2026-12-04

The first follow-up step is complete: the existing CNN was trained from a fresh seed-42 initialization for a complete 80-epoch OneCycle schedule. Label smoothing and other model changes were not included.

## Matched held-out results

Both checkpoints were evaluated on the same **3,836** shared test faces and labels. The 80-epoch recipe was preferred using validation macro-F1 before new test evaluation.

| Training recipe | Macro precision | Macro recall | Macro-F1 | Accuracy | Fear recall |
|---|---:|---:|---:|---:|---:|
| cnn_balanced_ce_40 | 66.05% | 66.70% | 0.6614 | 69.47% | 45.65% |
| cnn_onecycle80 | 68.75% | 69.76% | 0.6914 | 72.03% | 51.91% |

The best new checkpoint is **epoch 61**, selected from all 80 completed epochs. Validation macro-F1 rose from **0.6446 to 0.6758**. Shared-test macro-F1 rose from **0.6614 to 0.6914**, and fear recall from **45.65% to 51.91%**.

On the complete 4,123-image CNN test set, the new checkpoint scored **71.33% accuracy** and **0.6894 macro-F1**. These full-test numbers are separate from the matched comparison above.

## New checkpoint: per-class results

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| angry | 62.56% | 62.75% | 0.6266 | 639 |
| fear | 56.29% | 51.91% | 0.5401 | 655 |
| happy | 92.92% | 87.37% | 0.9006 | 1291 |
| sad | 61.26% | 65.86% | 0.6347 | 785 |
| surprised | 70.73% | 80.90% | 0.7548 | 466 |

## What changed

- Epoch budget: 40 to 80.
- Scheduler: validation-driven plateau reductions to a full batch-stepped OneCycle curve, with peak learning rate 0.002.
- Early stopping: disabled for the new cycle; validation still selects the checkpoint.
- The CNN architecture, original 48x48 grayscale inputs, balanced sampling, mild augmentation, seed, batch size 128, ordinary cross-entropy without label smoothing, original targets and weight decay 0.0001 remained fixed.
- AdamW momentum stayed fixed. The observed rate started at 8e-5, peaked at 2e-3, and ended at 8e-9 for the last optimizer update.

The recipe changes both training duration and LR policy, so it does not isolate their separate contributions. The new run took approximately 22.3 minutes of training-loop time. This remains a single-seed image-level comparison on the previously reported test set.

## Artifacts and checks

- [Executed notebook](../../notebooks/06_longer_cnn_schedule.ipynb)
- [Portable comparison report](report.html)
- [New checkpoint report](cnn_onecycle80/report.html)
- [Comparison CSV](comparison.csv)
- [Per-class CSV](per_class.csv)
- [Recorded plan](plan.json)
- [Frozen validation choice](selection.json)
- [Integrity checks](verification.json)
- [Independent learning-rate verification](lr_verification.json)

All 80 epochs and **12,080 optimizer/scheduler updates** were verified. Every recorded LR matched an independent PyTorch reference schedule. The test IDs/labels, original baseline checkpoint, manifest and feature archive were checked. The MLP checkpoint remained unchanged. The automated suite passed **28 tests**, and a two-epoch CNN GPU smoke run passed before full training.

The new local checkpoint is `cnn_onecycle80/best.pt`. The 40-epoch reference remains at `../balancing/cnn_balanced_ce/best.pt`. Label smoothing remains a separate next experiment.
