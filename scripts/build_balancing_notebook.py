"""Build the balancing notebook without clearing the four original notebooks."""

from build_notebooks import SETUP, code, md, save


def main():
    save("05_class_balancing.ipynb", [
        md('''
        # Class balancing, augmentation, label review, and focal loss

        This notebook documents the fixed experiment plan and displays the completed results.
        Original CNN/MLP weighted-loss runs remain the baselines. New strategies are selected by
        **validation macro-F1**, with choices frozen before evaluating the new checkpoints on test data.

        No feature extraction is run. All experiments use the original 48×48 images or supplied features.
        '''), code(SETUP),
        md("## Experiment plan and neural loss"),
        code('''
        from facial_emotion_recog_mamasita.experiments import experiment_configs, prepare_plan, finalize_suite
        from facial_emotion_recog_mamasita.training import make_data, train_model, seed_everything, balanced_sampler
        from facial_emotion_recog_mamasita.models import build_model
        from facial_emotion_recog_mamasita.losses import FocalLoss
        from facial_emotion_recog_mamasita.data import write_json

        STUDY = Path("results/balancing")
        if (STUDY / "plan.json").exists():
            show_json(STUDY / "plan.json")
        else:
            print("Generate the training-label review first, then prepare the study plan.")
        display(Code(inspect.getsource(balanced_sampler), language="python"))
        display(Code(inspect.getsource(FocalLoss), language="python"))
        '''),
        md('''
        The original baselines use inverse-frequency loss weights and ordinary shuffled training.
        The new sampler gives each class equal probability in expectation, draws with replacement,
        and preserves the number of draws per epoch. Validation and test loaders are never balanced.

        New sampler runs use **unit loss weights**. This isolates sampling from loss reweighting.
        The CNN no-augmentation run measures the contribution of mild image augmentation.
        Focal loss uses gamma=2 and the same sampler. MLP normalization is still fitted on unique
        training rows, before any resampling. The architectures and input sizes are unchanged.
        '''),
        md("## Training-only visual label review"),
        code('''
        show_json(STUDY / "label_review/review_summary.json")
        show_figures(STUDY / "label_review", "review_*.png")
        decisions = STUDY / "label_review/decisions.csv"
        if decisions.exists():
            with decisions.open(newline="", encoding="utf-8") as stream:
                changed = [row for row in csv.DictReader(stream) if row["action"] != "retain"]
            display(changed)
        '''),
        md('''
        The review contains 10 random faces per class and 10 targeted training disagreements per class.
        The latter are candidates for inspection, not automatic relabeling instructions. Recorded
        visible-expression corrections and cartoon exclusions are applied only in the separate
        reviewed-label variants. Original files and archive labels are preserved, and no validation
        or test target is changed. A single visual review is not independent annotation ground truth.
        '''),
        md("## Optional direct notebook training API"),
        code('''
        # Leave False to inspect completed results. Existing checkpoints are preserved.
        RUN_TRAINING = False
        if RUN_TRAINING:
            plan = prepare_plan()
            states = {}
            for name, config in experiment_configs():
                directory = Path(config.output_dir)
                if (directory / "training_summary.json").exists() and (directory / "metrics_val.json").exists():
                    print("Reusing completed run:", name)
                else:
                    seed_everything(config.seed)
                    data = make_data(config)
                    model = build_model(config.model, data.input_dim)
                    train_model(config, data=data, model=model, evaluate=False)
                states[name] = "trained"
            write_json(STUDY / "status.json", {"phase": "trained_validation_only", "runs": states})
        else:
            print("No training started. Displaying saved study results.")

        FINALIZE_REPORTS = False
        if FINALIZE_REPORTS:
            # Freeze validation choices first, then evaluate test predictions and generate reports.
            finalize_suite()
        '''),
        md("## Frozen validation selection"),
        code('''
        show_json(STUDY / "selection.json")
        show_figures(STUDY, "validation_selection.png")
        '''),
        md("## Precision, recall, and F1 for every strategy"),
        code('''
        import html
        summary_path = STUDY / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            fields = ["name", "val_macro_f1", "test_macro_precision", "test_macro_recall", "test_macro_f1",
                      "test_fear_precision", "test_fear_recall", "test_fear_f1"]
            table = "<table><tr>" + "".join("<th>" + key.replace("_", " ") + "</th>" for key in fields) + "</tr>"
            for row in summary["experiments"]:
                table += "<tr>"
                for key in fields:
                    value = row[key]
                    table += "<td>" + (f"{value:.4f}" if isinstance(value, float) else html.escape(str(value))) + "</td>"
                table += "</tr>"
            display(HTML(table + "</table>"))
            display(summary["checks"])
        else:
            print("Study results are not complete yet.")
        show_figures(STUDY, "*_precision_recall.png")
        '''),
        md("## Actual training exposure and selected-model comparison"),
        code('''
        show_figures(STUDY, "training_class_exposure.png")
        show_figures(STUDY, "augmentation_examples.png")
        show_figures(STUDY / "selected_comparison")
        if summary_path.exists():
            display(summary["selected"])
            print("Portable study report:", ROOT / STUDY / "report.html")
            print("Per-class precision/recall CSV:", ROOT / STUDY / "per_class.csv")
        '''),
        md('''
        ## Interpretation and limits

        Compare strategies using validation macro-F1, macro precision/recall, and the precision–recall
        tradeoff for fear. Improved fear recall can come with more false fear predictions. The selected
        checkpoint need not be the checkpoint with the highest test score: the choice was frozen first.

        All runs use one seed and an image-level split. The test set had already been reported for
        the baseline models; this study does not supply a new independent test dataset. The reviewed
        examples are a small partly targeted sample, so their correction rate does not estimate the
        overall annotation error rate. Classifier latency does not include MediaPipe or webcam processing.

        Method references: [PyTorch weighted sampler](https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.WeightedRandomSampler)
        and [the focal-loss paper](https://arxiv.org/abs/1708.02002).
        '''),
    ])


if __name__ == "__main__":
    main()
