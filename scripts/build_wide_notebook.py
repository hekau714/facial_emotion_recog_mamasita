"""Build only the wide-CNN architecture study notebook."""

from build_notebooks import SETUP, code, md, save


def main():
    save("07_wider_cnn.ipynb", [
        md('''
        # Wider CNN: the same 80-epoch training recipe

        Compare channels **32→64→128** (three stages) with **64→128→256→512**
        (four stages). Both train from scratch on the same original 48×48 grayscale images.
        No image upscaling, feature extraction, label smoothing, pretrained backbone,
        test-time augmentation or ensemble is added in this experiment.

        Both use seed 42, batch 128, balanced sampling, mild augmentation, ordinary
        cross-entropy and AdamW with weight decay 0.0001. The identical OneCycle trace
        runs for all 80 epochs; validation macro-F1 selects the checkpoint.
        '''), code(SETUP),
        md("## Architecture and recorded configuration"),
        code('''
        from facial_emotion_recog_mamasita.width_study import (
            STUDY, BASELINE, RUN, make_wide_config, prepare_wide_plan, finish_wide_study
        )
        from facial_emotion_recog_mamasita.models import CNN_CHANNELS, EmotionCNN, build_model
        from facial_emotion_recog_mamasita.training import (
            make_data, train_model, seed_everything, make_scheduler, run_epoch
        )
        config = make_wide_config()
        display(config)
        display(CNN_CHANNELS)
        display(Code(inspect.getsource(EmotionCNN), language="python"))
        display(Code(inspect.getsource(build_model), language="python"))
        show_json(STUDY / "plan.json")
        show_json(STUDY / "gpu_profile.json")
        '''),
        md('''
        Each stage contains two Conv-BatchNorm-ReLU blocks, max pooling and dropout.
        The wider CNN has **5,276,741 parameters**, versus **435,109** for the small CNN.
        This comparison changes both channel widths and the number of stages.
        The pooling grid remains 3×3 and the dense head retains 128 hidden units.
        '''),
        md("## Actual training and schedule implementation"),
        code('''
        display(Code(inspect.getsource(train_model), language="python"))
        display(Code(inspect.getsource(make_scheduler), language="python"))
        display(Code(inspect.getsource(run_epoch), language="python"))
        '''),
        md('''
        ## Optional direct notebook training

        Leave the switch below off to view saved results. Turning it on creates the
        actual wider model and trains it through the same Python API as the script.
        Completed results are reused. The code never invokes the data-extraction scripts.
        '''),
        code('''
        RUN_TRAINING = False
        if RUN_TRAINING:
            prepare_wide_plan()
            if not (RUN / "training_summary.json").exists():
                seed_everything(config.seed)
                data = make_data(config)
                model = build_model(config.model, data.input_dim, cnn_variant=config.cnn_variant)
                train_model(config, data=data, model=model, evaluate=False)
            display(finish_wide_study())
        else:
            print("Displaying saved results; no training started by this notebook.")
        '''),
        md("## Training curves, capacity and learning-rate schedule"),
        code('''
        show_json(RUN / "training_summary.json")
        show_figures(RUN, "learning_curves.png")
        show_figures(RUN, "learning_rate.png")
        show_figures(STUDY, "validation_curves.png")
        show_figures(STUDY, "parameter_counts.png")
        '''),
        md("## Validation choice and matched-test comparison"),
        code('''
        show_json(STUDY / "selection.json")
        if (STUDY / "comparison.csv").exists():
            with (STUDY / "comparison.csv").open(newline="", encoding="utf-8") as stream:
                display(list(csv.DictReader(stream)))
        show_figures(STUDY, "test_macro_metrics.png")
        show_figures(STUDY, "per_class_*.png")
        '''),
        md("## Wider checkpoint: per-class metrics, confusion and prediction examples"),
        code('''
        show_json(RUN / "classification_report_test_shared.json")
        show_figures(RUN, "test_shared_*.png")
        show_json(RUN / "metrics_test_full.json")
        '''),
        md("## Verification and interpretation"),
        code('''
        show_json(STUDY / "verification.json")
        print("Standalone report:", ROOT / STUDY / "report.html")
        print("Comparison table:", ROOT / STUDY / "comparison.csv")
        summary_path = STUDY / "README.md"
        if summary_path.exists():
            display(Markdown(summary_path.read_text(encoding="utf-8")))
        '''),
        md('''
        The preference is frozen using validation macro-F1 before evaluating the new
        test predictions. The shared-test comparison uses identical 3,836 faces and
        labels; the separate wider-CNN full test contains 4,123 faces.

        Verification checks that both runs used the same 12,080 update learning rates
        and identical per-epoch sampled class counts, and that the reference checkpoint,
        MLP checkpoint, manifest, supplied features and training source remain unchanged.

        These are single-seed results on a reused image-level test partition.
        More parameters do not guarantee a gain. This does not establish performance
        on unseen people or a live camera, and it does not isolate width from depth.
        '''),
    ])


if __name__ == "__main__":
    main()
