"""Build only the longer-schedule notebook, preserving existing experiment outputs."""

from build_notebooks import SETUP, code, md, save


def main():
    save("06_longer_cnn_schedule.ipynb", [
        md('''
        # Current CNN: 80 epochs with OneCycle

        This experiment tests the first training-recipe change only. It retains the current 48×48
        grayscale CNN, balanced sampler, mild augmentation, original training targets, seed 42,
        batch size 128, ordinary cross-entropy without label smoothing, and AdamW weight decay 0.0001.

        Compare the saved 40-epoch plateau-scheduler baseline with a fresh 80-epoch OneCycle run.
        Best checkpoints and the preference between recipes are selected by validation macro-F1.
        '''), code(SETUP),
        md("## Recorded plan and exact configuration"),
        code('''
        from facial_emotion_recog_mamasita.schedule_study import (
            STUDY, BASELINE, RUN, make_schedule_config, prepare_schedule_plan, finish_schedule_study
        )
        from facial_emotion_recog_mamasita.training import (
            make_data, train_model, seed_everything, make_scheduler, run_epoch
        )
        from facial_emotion_recog_mamasita.models import EmotionCNN

        config = make_schedule_config()
        display(config)
        show_json(STUDY / "plan.json")
        '''),
        md('''
        ## Schedule implementation

        The learning rate starts at 0.002 / 25 = 0.00008, rises for the first 30% of 80 epochs
        (24 epochs), then follows cosine decay toward 0.000000008. The scheduler steps **after each
        optimizer batch**. It never steps for validation batches. AdamW beta1 is kept fixed at 0.9.

        Early stopping is disabled for this run so the complete cycle can finish. Validation macro-F1
        still selects the saved checkpoint. An LR trace records the rate actually used for every
        update, rather than just a theoretical schedule.
        '''),
        code('''
        display(Code(inspect.getsource(make_scheduler), language="python"))
        display(Code(inspect.getsource(run_epoch), language="python"))
        '''),
        md("## Optional direct notebook training"),
        code('''
        # Leave False to display the completed experiment without retraining.
        RUN_TRAINING = False
        if RUN_TRAINING:
            prepare_schedule_plan()
            if not (RUN / "training_summary.json").exists():
                seed_everything(config.seed)
                data = make_data(config)
                model = EmotionCNN()
                train_model(config, data=data, model=model, evaluate=False)
            display(finish_schedule_study())
        else:
            print("Displaying saved results; no training started by this notebook.")
        '''),
        md("## Learning rate and training curves"),
        code('''
        show_json(RUN / "training_summary.json")
        show_figures(RUN, "learning_rate.png")
        show_figures(RUN, "learning_curves.png")
        show_figures(STUDY, "validation_curves.png")
        '''),
        md("## Validation-based choice and matched-test comparison"),
        code('''
        show_json(STUDY / "selection.json")
        comparison = STUDY / "comparison.csv"
        if comparison.exists():
            with comparison.open(newline="", encoding="utf-8") as stream:
                display(list(csv.DictReader(stream)))
        show_figures(STUDY, "test_macro_metrics.png")
        show_figures(STUDY, "per_class_*.png")
        '''),
        md("## New checkpoint: per-class metrics and errors"),
        code('''
        show_json(RUN / "classification_report_test_shared.json")
        show_figures(RUN, "test_shared_*.png")
        show_json(RUN / "metrics_test_full.json")
        '''),
        md("## Verification and interpretation"),
        code('''
        show_json(STUDY / "verification.json")
        print("Portable report:", ROOT / STUDY / "report.html")
        print("Comparison CSV:", ROOT / STUDY / "comparison.csv")
        '''),
        md('''
        The recipe changes both the epoch budget and the learning-rate policy, including its peak.
        A gain cannot be attributed separately to longer training or OneCycle from this comparison alone.
        The architecture, balancing, augmentation, inputs and loss remain fixed. Label smoothing,
        pretrained networks, larger models and model combinations belong to separate experiments.

        All test comparisons use identical held-out faces and labels. Test results do not select
        the checkpoint or recipe. These are single-seed image-level results on a previously reported
        test partition, rather than a new independent or subject-disjoint benchmark.

        [PyTorch OneCycleLR reference](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.OneCycleLR.html).
        '''),
    ])


if __name__ == "__main__":
    main()
