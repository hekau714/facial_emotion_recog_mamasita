# Full experiment results — 2026-12-03

**Latest follow-up, 2026-12-04:** the wider 64→128→256→512 CNN completed 80 epochs
with the same OneCycle recipe. Validation selected epoch 58. On the same 3,836 test
faces, macro precision was **70.09%**, macro recall **70.57%**, macro-F1 **0.7017**,
and accuracy **73.36%**. This improves overall macro-F1 by 0.0104 over the small
80-epoch CNN, with roughly 12 times as many parameters. Fear precision improved to
59.85%, but recall fell to 49.16%; its F1 remained approximately 0.540. See the
[architecture study](wide_cnn_study/README.md), [report](wide_cnn_study/report.html)
and executed notebook `07_wider_cnn.ipynb`. These remain single-seed results.

**Earlier schedule follow-up, 2026-12-04:** the small CNN completed 80 epochs with OneCycle.
Its validation-selected epoch 61 reached **0.6914 macro-F1**, **68.75% macro precision**,
and **69.76% macro recall** on the matched test set. See
[the schedule results](schedule_study/README.md) and [report](schedule_study/report.html).

**Follow-up balancing study completed 2026-12-04:** the selected balanced CNN reached
macro-F1 0.6614 and fear recall 45.65%. The selected MLP's test macro-F1 remained
effectively unchanged at 0.5738. See [the balancing results](balancing/README.md)
and [full report](balancing/report.html). The original baseline results below are preserved.

Both models used the saved deduplicated image-level split and seed 42. Existing
MediaPipe features were reused; feature extraction was not rerun. Checkpoints were
selected by validation macro-F1, followed by evaluation on held-out test data.

## Shared test comparison

The same **3,836** test faces and labels were used for both classifiers.

| Metric | CNN | Deep MLP |
|---|---:|---:|
| Accuracy | 67.47% | 61.31% |
| Balanced accuracy | 64.68% | 58.41% |
| Macro-F1 | 0.6364 | 0.5736 |
| Weighted-F1 | 0.6698 | 0.6115 |
| Cross-entropy | 0.8100 | 0.9681 |
| Macro one-vs-rest ROC-AUC | 0.9027 | 0.8618 |
| Learned parameters | 435,109 | 17,669 |
| Selected epoch | 22 | 6 |
| Completed epochs before early stopping | 30 | 14 |
| Best validation macro-F1 | 0.6278 | 0.5654 |

The CNN improved shared-test accuracy by **6.15 percentage points** and macro-F1
by **0.0628** in these runs. This is a single-seed pipeline comparison: the CNN used
19,240 training images, while the MLP used the 17,885 training images with features.

## Per-class F1 on the shared test set

| Class | CNN | Deep MLP | Test samples |
|---|---:|---:|---:|
| Angry | 0.5841 | 0.5098 | 639 |
| Fear | 0.4083 | 0.3333 | 655 |
| Happy | 0.8689 | 0.8268 | 1,291 |
| Sad | 0.5994 | 0.5511 | 785 |
| Surprised | 0.7213 | 0.6472 | 466 |

Fear was the weakest class for both models. See the normalized confusion matrices
for its confusion with sad, angry, and surprised expressions. Happy was the strongest
class in both runs. These observations describe this test set, not new people or
camera conditions.

## CNN full test set

The CNN's separate **4,123-face** test set includes images without saved features:
accuracy **66.50%**, balanced accuracy **64.11%**, and macro-F1 **0.6310**. Use the
shared-test numbers above for direct comparison with the MLP.

## Open the results

- [Model comparison report](comparison/report.html)
- [CNN report](cnn/report.html)
- [Deep MLP report](mlp/report.html)
- [Comparison table](comparison/comparison.csv)
- [Data audit](data/report.html)
- [Verification details](training_verification.json)

The reports embed their graphs and work as standalone HTML files. The notebooks
under `notebooks/` retain the same results and figures inline. The model checkpoints
are `cnn/best.pt` and `mlp/best.pt`; they are local artifacts ignored by Git.

Timing charts cover only batch-size-one classifier forward passes on the RTX 4060.
They exclude detection, preprocessing, transfers, and feature extraction. They do not
establish complete webcam speed. Live-camera behavior remains untested, and the
available data does not establish a person-disjoint evaluation split.
