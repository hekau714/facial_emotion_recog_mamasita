# Review diagnostics — 2026-12-04

Validation-only checks using the selected balanced CNN and MLP. No new training or test evaluation was performed. All comparisons use the same 3,833 validation faces with extracted features.

| Condition | Macro precision | Macro recall | Macro-F1 | Fear recall |
|---|---:|---:|---:|---:|
| cnn | 0.6451 | 0.6503 | 0.6452 | 0.3988 |
| cnn_flip_average | 0.6510 | 0.6563 | 0.6515 | 0.4108 |
| cnn_75_mlp_25 | 0.6577 | 0.6636 | 0.6580 | 0.4078 |
| cnn_tta_75_mlp_25 | 0.6595 | 0.6673 | 0.6601 | 0.3958 |
| cnn_mlp_equal | 0.6449 | 0.6568 | 0.6465 | 0.3553 |

Five MLP ensemble weights were checked: 0, 0.1, 0.25, 0.5 and 1. Among those, the 75% CNN / 25% MLP mixture had the highest validation macro-F1 without TTA. Adding CNN flip averaging raised overall macro-F1 slightly further but did not improve fear recall. These are candidate configurations, not newly confirmed test results.

An exact horizontal-reflection audit checked all 27,486 retained crops and found zero mirrored pairs, including across splits. Near-duplicates from different crops, rotations, resampling or other changes remain untested. The number of removed exact duplicates does not establish which augmentation pipeline, if any, produced them.

[Portable report](report.html) and [CSV metrics](validation_combinations.csv).
