# Balancing study protocol

The study keeps the original trained CNN and MLP as weighted-cross-entropy baselines.
All new runs use the saved deduplicated split, seed 42, the same model architectures,
40 maximum epochs, and validation macro-F1 early stopping with patience 8.

## Training strategies

| Strategy | Sampling | Loss weights | Loss | CNN augmentation | Reviewed targets |
|---|---|---|---|---|---|
| Original baseline | Shuffle without replacement | Inverse frequency | Cross-entropy | Yes | No |
| Balanced CE | Replacement, inverse-frequency sample probabilities | Unit | Cross-entropy | Yes | No |
| No-augmentation ablation (CNN only) | Same balanced sampler | Unit | Cross-entropy | No | No |
| Balanced focal | Same balanced sampler | Unit | Focal, gamma=2 | Yes | No |
| Reviewed-label variant | Same balanced sampler | Unit | Cross-entropy | Yes | Training only |

MLP runs consume the existing 52 blendshape scores and do not use image augmentation.
CNN runs continue to consume original 48×48 grayscale crops, not the upscaled borders.
MLP normalization is fitted on unique training rows before sampling. No extraction is run.

The sampler assigns each example a weight `1 / training_class_count`, uses replacement,
and draws the same number of examples as the training dataset size per epoch. This gives
equal class probability in expectation without imposing exact class counts in each batch.
Observed class counts are logged for every epoch. Full inverse-frequency loss weights
are switched off for the sampler experiments to separate the balancing mechanisms.

Focal loss is implemented on logits as `(1 - p_true)^2 * cross_entropy`. The probability
is derived from unweighted cross-entropy, before any optional alpha weight. Gamma zero
is tested to recover ordinary cross-entropy, and extreme-logit gradients are checked.
Loss magnitudes from focal and cross-entropy are not directly comparable.

## Visual review

The review includes 50 random training images (10 per class) and 50 training images
with strong baseline-CNN disagreements (10 per class). The images, original labels,
predictions, and explicit decisions are saved under `label_review/`.

The visual review proposed 25 expression-target corrections for visible smiles and
excluded four stylized/cartoon images from the photographic-face training variant.
The remaining 71 were retained, including ambiguous examples. These are single,
non-blinded visual-review decisions, not independently adjudicated ground truth.
Model disagreement alone is not a relabeling rule. Because half the candidates were
targeted, the correction rate is not an estimate of dataset-wide annotation noise.

Only the separately named reviewed-label runs use these decisions. They operate on
training-row copies, leaving original files, feature archive labels, the saved manifest,
and all validation/test targets unchanged. The MLP can reuse its feature vectors with
revised training targets because extracting facial geometry does not depend on the
emotion label. Checkpoints store the review CSV fingerprint for reproducibility.

## Selection and evaluation

Each candidate first completes training and validation-only evaluation. No new test
prediction files are written at that stage. The original baselines are reevaluated on
their unchanged validation cohorts. The highest validation macro-F1 is selected within
each model family, and checkpoint hashes and choices are frozen in `selection.json`.

Only after freezing are new candidates evaluated on the held-out test data. Reporting
all candidate test results is an ablation analysis; the selected model is not changed
to the candidate with the highest test score. The CNN uses its full validation cohort,
while the MLP uses validation images with features. All direct test comparisons use
the exact same 3,836 shared test faces and labels. The CNN also reports its full test set.

Metrics include macro precision, recall and F1; per-class precision, recall, F1 and
support; balanced accuracy; confusion matrices; ROC/PR curves; and fear-specific
precision/recall tradeoffs. Reports also compare actual training exposure. Validation
and test sets are neither oversampled nor rebalanced.

This is a single-seed study on an image-level split without subject IDs. The test set
was already reported for the original baselines; it is not a newly collected independent
holdout. Classifier timing excludes detection, feature extraction, and webcam processing.

References: [PyTorch weighted sampling](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.WeightedRandomSampler),
[Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002).
