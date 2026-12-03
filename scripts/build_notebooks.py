"""Regenerate the four notebook walkthroughs from reviewable Python text.

This generates notebook files only; it never trains a model or extracts features.
"""

import json
import textwrap
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = '''
from pathlib import Path
import os
import sys
import json
import csv
import inspect
from IPython.display import display, Markdown, Code, Image as NotebookImage, HTML

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
            if (p / "src/facial_emotion_recog_mamasita").is_dir())
os.chdir(ROOT)
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

def show_figures(directory, pattern="*.png"):
    paths = sorted(Path(directory).glob(pattern))
    if not paths:
        print("No saved figures yet. Run the experiment first.")
    for path in paths:
        display(Markdown("**" + path.stem.replace("_", " ") + "**"))
        display(NotebookImage(filename=str(path)))

def show_json(path):
    path = Path(path)
    if path.exists():
        display(json.loads(path.read_text(encoding="utf-8")))
    else:
        print(f"Not generated yet: {path}")

print("Project:", ROOT)
'''


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(source).strip() + "\n"}


def code(source):
    return {"cell_type": "code", "metadata": {}, "source": textwrap.dedent(source).strip() + "\n",
            "execution_count": None, "outputs": []}


def save(name, cells):
    for index, cell in enumerate(cells):
        cell["id"] = uuid.uuid5(uuid.NAMESPACE_URL, f"{name}:{index}").hex[:12]
    notebook = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3 (project .venv)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}
    path = ROOT / "notebooks" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(path)


def main():
    save("01_data_and_features.ipynb", [
        md('''
        # Data audit and existing MediaPipe features

        We classify **angry, fear, happy, sad, surprised**. The CNN learns from 48×48 face images;
        the comparison deep MLP learns from the existing feature archive. No extraction scripts run here.

        Run this notebook first. It creates a fixed 70/15/15 split only if one does not already exist.
        It then displays actual dataset counts, extraction coverage, and training-image examples.
        '''), code(SETUP),
        md("## Inspect the supplied archive"),
        code('''
        import numpy as np
        from facial_emotion_recog_mamasita.data import (
            CLASSES, DEFAULT_RAW_ROOT, load_features, prepare_data, read_manifest
        )
        from facial_emotion_recog_mamasita.plots import data_report

        FEATURES = Path("datasets/features.npz")
        RAW_ROOT = Path(DEFAULT_RAW_ROOT)
        PREPARED = Path("datasets/prepared")
        with np.load(FEATURES, allow_pickle=False) as archive:
            for name in archive.files:
                print(name, archive[name].shape, archive[name].dtype)
            print("Archive class order:", archive["classes"].tolist())
            print("Archive class counts:", np.bincount(archive["y"]).tolist())
        '''),
        md('''
        ## Clean images, match paths, and freeze the split

        Hash decoded grayscale pixels to remove exact copies. Exclude every copy of an image that
        appears under different labels. Prefer a duplicate copy with existing features when possible.
        Path matching uses class and filename, so paths saved on another Windows machine still work.

        A prepared manifest is reused on subsequent runs. To deliberately create another split, choose
        another output directory; changing this split invalidates comparisons with existing checkpoints.
        '''),
        code('''
        if not (PREPARED / "manifest.csv").exists():
            prepare_data(RAW_ROOT, FEATURES, PREPARED, seed=42)
        rows, audit = read_manifest(PREPARED)
        display(audit)
        '''),
        md("## Saved graphs and portable report"),
        code('''
        data_report(PREPARED, "results/data")
        show_figures("results/data")
        print("Standalone report:", (ROOT / "results/data/report.html"))
        '''),
        md('''
        ## Evaluation protocol and limitations

        - Both models use the same saved split. MLP inputs and their normalization come only from
          the appropriate partition; normalization is fitted on training rows only.
        - The CNN may train on additional images without extracted features. Compare both models on
          `test_shared`; separately report the CNN's `test_full` result and feature coverage.
        - Pick checkpoints and hyperparameters using validation macro-F1. Inspect final test results
          after model selection, and do not repeatedly tune against them.
        - Exact deduplication does not remove all near-duplicates. No identity metadata is available,
          so this is an image-level split and does not establish generalization to unseen people.
        - There is no neutral class. Softmax scores do not establish the person's internal emotion.
        '''),
    ])
    for kind, number in (("cnn", "02"), ("mlp", "03")):
        is_cnn = kind == "cnn"
        model_name = "EmotionCNN" if is_cnn else "EmotionMLP"
        introduction = (
            "The primary model learns expression cues directly from grayscale face crops. "
            "Three convolutional stages retain a coarse spatial grid before the classification head."
            if is_cnn else
            "The comparison model learns a five-class decision function from the saved 52 MediaPipe "
            "blendshape scores. This is a deep neural classifier, not an SVM or a rule system. "
            "Landmarks and combined inputs are optional ablations."
        )
        save(f"{number}_{kind}_experiment.ipynb", [
            md(f"# {kind.upper()} expression-recognition experiment\n\n{introduction}\n\n"
               "The notebook calls the Python training API directly. It does not launch a script. "
               "Architecture, optimization, and evaluation use the same implementation as the CLI."),
            code(SETUP),
            code(f'''
            import torch
            from facial_emotion_recog_mamasita.models import {model_name}
            from facial_emotion_recog_mamasita.training import (
                TrainConfig, make_data, train_model, seed_everything, resolve_device
            )
            from facial_emotion_recog_mamasita.evaluation import evaluate_run

            print("PyTorch:", torch.__version__)
            print("Device:", resolve_device())
            display(Code(inspect.getsource({model_name}), language="python"))
            '''),
            md('''
            ## Configuration

            The output directory preserves the experiment. Choose a new directory for another run;
            training will not silently overwrite a checkpoint. `workers=0` works in Windows notebooks.
            Set `max_per_class=10` and `epochs=1` only for a smoke check; such reports are marked accordingly.
            '''),
            code(f'''
            config = TrainConfig(
                model="{kind}",
                prepared_dir="datasets/prepared",
                features_path="datasets/features.npz",
                output_dir="results/{kind}",
                feature_mode="blendshapes",
                epochs=40,
                batch_size=128,
                learning_rate=1e-3,
                weight_decay=1e-4,
                patience=8,
                seed=42,
                device="auto",
                workers=0,
                augment={is_cnn},
            )
            # Explicit opt-in: opening or running the notebook does not launch full training by default.
            RUN_TRAINING = False
            display(config)
            '''),
            md('''
            ## Construct the inputs and neural model

            CNN augmentation applies only to training crops. MLP normalization is fitted using only
            training features and stored in the checkpoint. Inverse-frequency loss weights are also
            computed from the training partition. No classical machine-learning classifier is used.
            '''),
            code(f'''
            data = None
            model = None
            if RUN_TRAINING:
                seed_everything(config.seed)
                data = make_data(config)
                model = {model_name}({'' if is_cnn else 'input_dim=data.input_dim'})
                print(model)
                print("Train / validation:", len(data.datasets["train"]), len(data.datasets["val"]))
                print("Parameters:", sum(parameter.numel() for parameter in model.parameters()))
            else:
                print("Training disabled. Set RUN_TRAINING=True to build and train this experiment.")
            '''),
            md('''
            ## Train, select, and evaluate

            Optimization uses AdamW and weighted cross-entropy on raw logits. Each epoch records
            training and validation loss, accuracy, and macro-F1. A learning-rate scheduler and early
            stopping monitor **validation macro-F1**. Only the selected checkpoint is evaluated on test data.

            The saved training and validation loss curves both use the same training-derived class weights.
            The final report also includes ordinary, unweighted test cross-entropy.
            '''),
            code('''
            if RUN_TRAINING:
                summary = train_model(config, data=data, model=model)
                display(summary)
            else:
                print("No training started. Existing results, if present, are displayed below.")
            '''),
            md("## Learning curves"),
            code('''
            show_figures(config.output_dir, "learning_curves.png")
            show_json(Path(config.output_dir) / "training_summary.json")
            '''),
            md("## Held-out metrics, confusion matrices, ROC/PR curves, and prediction examples"),
            code('''
            show_json(Path(config.output_dir) / "metrics_test_shared.json")
            show_json(Path(config.output_dir) / "classification_report_test_shared.json")
            show_figures(config.output_dir, "test_shared_*.png")
            '''),
            *([
                md("## Full CNN test set, including faces without features"),
                code('''
                show_json(Path(config.output_dir) / "metrics_test_full.json")
                show_figures(config.output_dir, "test_full_*.png")
                '''),
            ] if is_cnn else []),
            md('''
            ## Reproduce reports from a checkpoint

            Set `REGENERATE_REPORTS=True` to rerun evaluation without training. Use this for reproducing
            saved figures, not for selecting new hyperparameters against test results. The HTML report
            embeds its figures and can be shared as a standalone file.
            '''),
            code('''
            REGENERATE_REPORTS = False
            if REGENERATE_REPORTS:
                display(evaluate_run(config.output_dir))
            report = Path(config.output_dir) / "report.html"
            print("Portable report:", ROOT / report)
            '''),
        ])
    save("04_model_comparison.ipynb", [
        md('''
        # CNN vs deep MLP

        Train both experiments first, through scripts or notebooks. This notebook compares their saved
        predictions on **identical test sample IDs and labels**. It rejects mismatched manifests,
        feature archives, test sets, or smoke/full experiment combinations.
        '''), code(SETUP),
        code('''
        from facial_emotion_recog_mamasita.evaluation import compare_runs

        CNN_DIR = Path("results/cnn")
        MLP_DIR = Path("results/mlp")
        OUTPUT_DIR = Path("results/comparison")
        ready = all((directory / "metrics_test_shared.json").exists() for directory in (CNN_DIR, MLP_DIR))
        if ready:
            summary = compare_runs(CNN_DIR, MLP_DIR, OUTPUT_DIR)
            display(summary)
        else:
            print("Train and evaluate both models first. No comparison scores have been invented.")
        '''),
        md("## Overall metrics and per-class F1"),
        code('''
        if ready:
            show_figures(OUTPUT_DIR)
            with (OUTPUT_DIR / "comparison.csv").open(newline="", encoding="utf-8") as stream:
                display(list(csv.DictReader(stream)))
            print("Portable comparison:", ROOT / OUTPUT_DIR / "report.html")
        '''),
        md('''
        ## Interpretation

        Discuss macro-F1 and the per-class confusion patterns alongside accuracy. Do not infer which
        model wins before running the experiments. CNN training can use additional images without features,
        so this is a comparison of the implemented pipelines rather than architecture alone.

        Classifier latency excludes face detection, feature extraction, image processing, and transfers.
        An MLP can have a faster forward pass while its complete MediaPipe pipeline takes longer.
        Measure total webcam latency separately before making real-time performance claims.

        State the exact deduplication policy, absence of identity-disjoint partitions, and lack of a
        neutral class in your project report. Scores from tiny smoke runs are software checks only.
        '''),
    ])


if __name__ == "__main__":
    main()
