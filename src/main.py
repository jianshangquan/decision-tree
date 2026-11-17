"""CLI entry point — command-line မှ ခေါ်သည့် အဓိက ဖိုင်။

subcommand များ —
  data  → synthetic classification ဒေတာ ထုတ် / သိမ်း
  run   → decision tree fit လုပ်ပြီး ပုံ + metrics ရေး
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import (
    CRITERION,
    MAX_DEPTH,
    MIN_SAMPLES_LEAF,
    MIN_SAMPLES_SPLIT,
    OUTPUT_DIR,
    SEED,
    TEST_RATIO,
)
from dataset import ensure_dataset, train_test_split
from decision_tree import (
    DecisionTreeClassifier,
    accuracy_score,
    confusion_matrix,
)
from visualize import (
    plot_confusion,
    plot_decision_boundary,
    plot_feature_importance,
    plot_tree,
)


def cmd_data(arguments: argparse.Namespace) -> None:
    """`data` command — classification dataset ထုတ်ပြီး CSV သိမ်းသည်။"""
    features, labels, centers = ensure_dataset(
        force=arguments.force, seed=arguments.seed
    )
    dataset_path = Path(__file__).resolve().parents[1] / "dataset" / "classification.csv"

    class_counts: dict[int, int] = {}
    for label in labels:
        class_counts[label] = class_counts.get(label, 0) + 1

    print(f"Saved {len(features)} samples → {dataset_path}")
    print(f"  features={len(features[0])}  classes={len(centers)}")
    print(f"  class counts: {dict(sorted(class_counts.items()))}")
    print(f"  centers: {centers}")


def cmd_run(arguments: argparse.Namespace) -> None:
    """`run` command — fit လုပ်ပြီး output/ သို့ ရလဒ်ရေးသည်။"""
    features, labels, centers = ensure_dataset(force=False, seed=arguments.seed)
    train_features, train_labels, test_features, test_labels = train_test_split(
        features,
        labels,
        test_ratio=arguments.test_ratio,
        seed=arguments.seed,
    )

    model = DecisionTreeClassifier(
        max_depth=arguments.max_depth,
        min_samples_split=arguments.min_samples_split,
        min_samples_leaf=arguments.min_samples_leaf,
        criterion=arguments.criterion,
    )
    model.fit(train_features, train_labels)

    train_predictions = model.predict(train_features)
    test_predictions = model.predict(test_features)
    train_accuracy = accuracy_score(train_labels, train_predictions)
    test_accuracy = accuracy_score(test_labels, test_predictions)

    classes = sorted(set(labels))
    matrix = confusion_matrix(test_labels, test_predictions, classes)
    rules = model.export_rules()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    boundary_path = OUTPUT_DIR / "decision_boundary.png"
    tree_path = OUTPUT_DIR / "tree.png"
    confusion_path = OUTPUT_DIR / "confusion.png"
    importance_path = OUTPUT_DIR / "feature_importance.png"
    result_path = OUTPUT_DIR / "result.json"
    metrics_path = OUTPUT_DIR / "metrics.json"

    # အပြည့်အစုံ ဒေတာပေါ်တွင် boundary (train+test)
    plot_decision_boundary(
        features,
        labels,
        model,
        boundary_path,
        title=(
            f"Decision boundary "
            f"(depth={model.depth_}, leaves={model.n_leaves_}, "
            f"criterion={arguments.criterion})"
        ),
    )
    plot_tree(
        model,
        tree_path,
        title=f"Decision tree (max_depth={arguments.max_depth})",
    )
    plot_confusion(
        matrix,
        classes,
        confusion_path,
        title=f"Confusion matrix (test acc={test_accuracy:.3f})",
    )
    plot_feature_importance(
        model.feature_importances_,
        importance_path,
        title="Feature importance",
    )

    result = {
        "classes": classes,
        "centers": centers,
        "train_predictions": train_predictions,
        "train_labels": train_labels,
        "test_predictions": test_predictions,
        "test_labels": test_labels,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "confusion_matrix": matrix,
        "feature_importances": model.feature_importances_,
        "rules": rules,
        "depth": model.depth_,
        "n_leaves": model.n_leaves_,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")

    metrics = {
        "n_samples": len(features),
        "n_train": len(train_features),
        "n_test": len(test_features),
        "n_features": len(features[0]),
        "n_classes": len(classes),
        "max_depth": arguments.max_depth,
        "min_samples_split": arguments.min_samples_split,
        "min_samples_leaf": arguments.min_samples_leaf,
        "criterion": arguments.criterion,
        "test_ratio": arguments.test_ratio,
        "tree_depth": model.depth_,
        "n_leaves": model.n_leaves_,
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "feature_importances": model.feature_importances_,
        "confusion_matrix": matrix,
        "seed": arguments.seed,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"Tree depth={model.depth_}  leaves={model.n_leaves_}")
    print(f"Train accuracy: {train_accuracy:.4f}")
    print(f"Test accuracy:  {test_accuracy:.4f}")
    print(f"Feature importances: {model.feature_importances_}")
    print(f"Rules ({len(rules)} leaves):")
    for rule in rules[:8]:
        print(f"  {rule}")
    if len(rules) > 8:
        print(f"  ... ({len(rules) - 8} more)")
    print(f"Wrote {boundary_path}")
    print(f"Wrote {tree_path}")
    print(f"Wrote {confusion_path}")
    print(f"Wrote {importance_path}")
    print(f"Wrote {result_path}")
    print(f"Wrote {metrics_path}")


def build_cmd_parser() -> argparse.ArgumentParser:
    """argparse subcommands တည်ဆောက်သည်။"""
    parser = argparse.ArgumentParser(
        description="Pure-Python decision tree experiment"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_parser = subparsers.add_parser(
        "data", help="Generate synthetic classification dataset"
    )
    data_parser.add_argument(
        "--force", action="store_true", help="Regenerate even if CSV exists"
    )
    data_parser.add_argument("--seed", type=int, default=SEED)
    data_parser.set_defaults(func=cmd_data)

    run_parser = subparsers.add_parser("run", help="Fit model and write plots/metrics")
    run_parser.add_argument("--max-depth", type=int, default=MAX_DEPTH, dest="max_depth")
    run_parser.add_argument(
        "--min-samples-split",
        type=int,
        default=MIN_SAMPLES_SPLIT,
        dest="min_samples_split",
    )
    run_parser.add_argument(
        "--min-samples-leaf",
        type=int,
        default=MIN_SAMPLES_LEAF,
        dest="min_samples_leaf",
    )
    run_parser.add_argument(
        "--criterion",
        choices=["gini", "entropy"],
        default=CRITERION,
    )
    run_parser.add_argument(
        "--test-ratio", type=float, default=TEST_RATIO, dest="test_ratio"
    )
    run_parser.add_argument("--seed", type=int, default=SEED)
    run_parser.set_defaults(func=cmd_run)

    return parser


def main() -> None:
    parser = build_cmd_parser()
    arguments = parser.parse_args()
    arguments.func(arguments)


if __name__ == "__main__":
    main()
