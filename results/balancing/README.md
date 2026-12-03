# Class balancing results — 2026-12-04

Completed seven new full-data runs and compared them with the two preserved weighted-loss baselines. All direct test comparisons use the same 3,836 faces. Strategy choices were frozen from validation macro-F1 before evaluating the new test predictions.

## Selected models

Balanced sampling with ordinary cross-entropy was selected for both model families. The CNN retains mild image augmentation. Both selected runs keep the original training labels.

| Model | Macro precision | Macro recall | Macro-F1 | Fear precision | Fear recall | Selected epoch |
|---|---:|---:|---:|---:|---:|---:|
| CNN | 66.05% | 66.70% | 0.6614 | 53.30% | 45.65% | 35 |
| MLP | 57.09% | 58.87% | 0.5738 | 41.98% | 29.16% | 24 |

The CNN improved from macro-F1 **0.6364 to 0.6614**, with fear recall increasing from **34.35% to 45.65%** and fear precision from **50.34% to 53.30%**. Its accuracy rose from 67.47% to 69.47%. On the complete 4,123-face CNN test set, accuracy is 68.42% and macro-F1 is 0.6556.

The MLP result is effectively unchanged on test macro-F1 (**0.5736 to 0.5738**), despite better validation macro-F1. Its macro precision decreased slightly and recall increased slightly. This is not evidence of a substantial MLP improvement.

## All experiments

| Experiment | Val macro-F1 | Test macro-P | Test macro-R | Test macro-F1 | Fear P | Fear R |
|---|---:|---:|---:|---:|---:|---:|
| baseline_cnn | 0.6278 | 0.6355 | 0.6468 | 0.6364 | 0.5034 | 0.3435 |
| baseline_mlp | 0.5654 | 0.5721 | 0.5841 | 0.5736 | 0.3918 | 0.2901 |
| cnn_balanced_ce **[selected]** | 0.6446 | 0.6605 | 0.6670 | 0.6614 | 0.5330 | 0.4565 |
| cnn_balanced_ce_noaug | 0.6324 | 0.6549 | 0.6457 | 0.6486 | 0.5024 | 0.4809 |
| cnn_balanced_focal | 0.6154 | 0.6231 | 0.6472 | 0.6286 | 0.4687 | 0.3542 |
| cnn_balanced_ce_reviewed | 0.6400 | 0.6602 | 0.6710 | 0.6589 | 0.5609 | 0.3725 |
| mlp_balanced_ce **[selected]** | 0.5801 | 0.5709 | 0.5887 | 0.5738 | 0.4198 | 0.2916 |
| mlp_balanced_focal | 0.5701 | 0.5585 | 0.5771 | 0.5599 | 0.4142 | 0.2397 |
| mlp_balanced_ce_reviewed | 0.5704 | 0.5661 | 0.5835 | 0.5654 | 0.4250 | 0.2336 |

## What the experiments show

- Balanced sampling plus ordinary cross-entropy gave the best validation macro-F1 in each family. Observed training exposure was approximately 20% per class; validation and test distributions were unchanged.
- Removing CNN augmentation reduced selected validation and shared-test macro-F1. It increased fear recall, but reduced fear precision; the full tradeoff is reported.
- Focal loss with gamma=2 did not outperform ordinary cross-entropy in either family in this fixed study.
- The review inspected 100 training faces: 50 random and 50 targeted disagreements. The optional review variants used 25 proposed visible-expression label corrections and four cartoon/stylized-image exclusions. These variants did not beat ordinary balanced sampling on validation macro-F1. Original files and labels were preserved.
- The reviewed-label CNN had slightly higher test accuracy than the selected CNN, but lower validation and test macro-F1. It was not selected using that accuracy.
- Differences are from single-seed runs. The label review was non-blinded and is not independent ground truth. No subject-disjoint or live-camera performance claim follows from this study.

## Artifacts

- [Portable full report](report.html)
- [Selected CNN vs MLP report](selected_comparison/report.html)
- [All experiment metrics](ablation.csv)
- [Per-class precision, recall and F1](per_class.csv)
- [Training-label review](label_review/report.html)
- [Explicit label-review decisions](label_review/decisions.csv)
- [Frozen selection](selection.json)
- [Verification](verification.json)
- [Study protocol](methodology.md)
- [Executed notebook](../../notebooks/05_class_balancing.ipynb)

Selected checkpoints: `cnn_balanced_ce/best.pt` and `mlp_balanced_ce/best.pt`. The MLP checkpoint is included in Git alongside the two selected 80-epoch CNNs listed in `../model_catalog.json`. Other experiment weights, including the original checkpoints at `../cnn/best.pt` and `../mlp/best.pt`, remain local and ignored by Git.
