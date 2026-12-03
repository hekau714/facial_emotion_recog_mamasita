# Wider CNN architecture study — 2026-12-04

Both CNNs completed **80 epochs** on the same original 48×48 grayscale images, with
the same OneCycle schedule, seed 42, batch 128, balanced sampler, mild augmentation,
unsmoothed cross-entropy and AdamW weight decay 0.0001. Only the architecture changed:
three stages with channels 32→64→128 versus four stages with 64→128→256→512.

Each stage has two Conv-BatchNorm-ReLU blocks, max pooling and dropout. The pooling
grid remains 3×3 and the dense head has 128 hidden units. The input width of the
head increases with the final convolution width.

## Identical 3,836-face shared test set

| Metric | Small CNN, 80 epochs | Wider CNN, 80 epochs |
|---|---:|---:|
| Parameters | 435,109 | 5,276,741 |
| Selected epoch | 61 | 58 |
| Best validation macro-F1 | 0.6758 | 0.6875 |
| Test macro precision | 68.75% | 70.09% |
| Test macro recall | 69.76% | 70.57% |
| Test macro-F1 | 0.6914 | 0.7017 |
| Test accuracy | 72.03% | 73.36% |
| Fear precision | 56.29% | 59.85% |
| Fear recall | 51.91% | 49.16% |
| Fear F1 | 0.5401 | 0.5398 |
| Training minutes | 22.27 | 27.08 |

Validation selected **wide80** before the new test evaluation. The wider CNN's
shared-test macro-F1 changed by **+0.0104**. This is a single-seed comparison;
it changes both width and depth and does not establish statistical significance.

The wider CNN's separate **4,123-face** full test has macro-F1 **0.7013**
and accuracy **72.74%**. Use the shared-test table for comparisons.

All 80 epochs and 12,080 optimizer/scheduler updates completed. Saved LR traces and
per-epoch sampled class counts match the small CNN exactly. The original checkpoint,
MLP checkpoint, manifest, supplied feature archive and frozen training source hashes
remain unchanged. Selection was recorded before generating the new test report.

## Artifacts

- [Standalone report with embedded figures](report.html)
- [Comparison CSV](comparison.csv) and [per-class CSV](per_class.csv)
- [Recorded plan](plan.json), [validation choice](selection.json), [verification](verification.json)
- [Wider CNN report](cnn_wide_onecycle80/report.html)
- [Executed notebook](../../notebooks/07_wider_cnn.ipynb)

The wider checkpoint is `cnn_wide_onecycle80/best.pt` (included in Git as a selected model).
Run `scripts/train_wide_cnn.py` from the project root to train a new installation or
reuse these completed results. The notebook leaves `RUN_TRAINING=False` for viewing.
No data extraction, label smoothing, pretrained backbone, ensemble or flip TTA was run.

These are results on a reused image-level test split. Subject IDs are unavailable,
and near-duplicates beyond exact pixels may remain. Live camera performance is untested.
