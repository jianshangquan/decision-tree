"""matplotlib ဖြင့် ပုံဆွဲ။ input များသည် plain Python list များ။"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # GUI မလို — ဖိုင်သို့ တိုက်ရိုက် သိမ်း
import matplotlib.pyplot as plt

from decision_tree import DecisionTreeClassifier, TreeNode

# class အရောင်များ (အတန်း များရင် cycle)
CLASS_COLORS = [
    "#2563eb",
    "#dc2626",
    "#16a34a",
    "#ca8a04",
    "#7c3aed",
    "#0891b2",
]


def _color_for_class(class_id: int) -> str:
    return CLASS_COLORS[int(class_id) % len(CLASS_COLORS)]


def plot_decision_boundary(
    features: list[list[float]],
    labels: list[int],
    model: DecisionTreeClassifier,
    path: Path,
    title: str = "Decision boundary",
    grid_size: int = 120,
) -> None:
    """2D scatter + အရောင်ခြယ် decision regions။"""
    if not features or len(features[0]) < 2:
        raise ValueError("need at least 2 features for decision boundary plot")

    x_values = [row[0] for row in features]
    y_values = [row[1] for row in features]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    x_pad = (x_max - x_min) * 0.08 + 0.1
    y_pad = (y_max - y_min) * 0.08 + 0.1
    x_min -= x_pad
    x_max += x_pad
    y_min -= y_pad
    y_max += y_pad

    # grid ပေါ်တွင် predict → region အရောင်
    step_x = (x_max - x_min) / (grid_size - 1)
    step_y = (y_max - y_min) / (grid_size - 1)
    grid_points: list[list[float]] = []
    grid_xs: list[float] = []
    grid_ys: list[float] = []
    for row_index in range(grid_size):
        for col_index in range(grid_size):
            x_coord = x_min + col_index * step_x
            y_coord = y_min + row_index * step_y
            grid_points.append([x_coord, y_coord])
            grid_xs.append(x_coord)
            grid_ys.append(y_coord)

    grid_predictions = model.predict(grid_points)

    figure, axes = plt.subplots(figsize=(7.5, 6))
    for class_id in sorted(set(grid_predictions)):
        xs = [
            grid_xs[index]
            for index in range(len(grid_predictions))
            if grid_predictions[index] == class_id
        ]
        ys = [
            grid_ys[index]
            for index in range(len(grid_predictions))
            if grid_predictions[index] == class_id
        ]
        axes.scatter(
            xs,
            ys,
            s=8,
            alpha=0.18,
            linewidths=0,
            c=_color_for_class(class_id),
            marker="s",
        )

    for class_id in sorted(set(labels)):
        xs = [
            features[index][0]
            for index in range(len(features))
            if labels[index] == class_id
        ]
        ys = [
            features[index][1]
            for index in range(len(features))
            if labels[index] == class_id
        ]
        axes.scatter(
            xs,
            ys,
            s=28,
            alpha=0.9,
            linewidths=0.4,
            edgecolors="white",
            c=_color_for_class(class_id),
            label=f"class {class_id}",
        )

    axes.set_title(title)
    axes.set_xlabel("x0")
    axes.set_ylabel("x1")
    axes.legend(loc="best")
    axes.grid(True, alpha=0.25)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_confusion(
    matrix: list[list[int]],
    classes: list[int],
    path: Path,
    title: str = "Confusion matrix",
) -> None:
    """Confusion matrix heatmap။"""
    figure, axes = plt.subplots(figsize=(5.5, 4.8))
    image = axes.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)

    axes.set_xticks(range(len(classes)))
    axes.set_yticks(range(len(classes)))
    axes.set_xticklabels([str(class_id) for class_id in classes])
    axes.set_yticklabels([str(class_id) for class_id in classes])
    axes.set_xlabel("predicted")
    axes.set_ylabel("true")
    axes.set_title(title)

    max_value = max((value for row in matrix for value in row), default=1)
    for row_index in range(len(classes)):
        for col_index in range(len(classes)):
            value = matrix[row_index][col_index]
            color = "white" if value > max_value * 0.55 else "black"
            axes.text(
                col_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color=color,
                fontsize=11,
            )

    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_feature_importance(
    importances: list[float],
    path: Path,
    feature_names: list[str] | None = None,
    title: str = "Feature importance",
) -> None:
    """Bar chart — normalized feature importance။"""
    names = feature_names or [f"x{index}" for index in range(len(importances))]
    figure, axes = plt.subplots(figsize=(6, 4))
    axes.bar(
        names,
        importances,
        color="#2563eb",
        alpha=0.85,
        width=0.55,
    )
    axes.set_ylim(0.0, max(1.0, max(importances) * 1.15 if importances else 1.0))
    axes.set_title(title)
    axes.set_ylabel("importance")
    axes.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _layout_tree(
    node: TreeNode,
    depth: int,
    x_left: float,
    x_right: float,
    positions: dict[int, tuple[float, float]],
    edges: list[tuple[int, int, str]],
    node_id_counter: list[int],
) -> int:
    """tree node များကို 2D coordinates သတ်မှတ်သည်။"""
    node_id = node_id_counter[0]
    node_id_counter[0] += 1
    x_coord = (x_left + x_right) / 2.0
    y_coord = -float(depth)
    positions[node_id] = (x_coord, y_coord)

    if node.left is not None and node.right is not None:
        mid = (x_left + x_right) / 2.0
        left_id = _layout_tree(
            node.left, depth + 1, x_left, mid, positions, edges, node_id_counter
        )
        right_id = _layout_tree(
            node.right, depth + 1, mid, x_right, positions, edges, node_id_counter
        )
        edges.append((node_id, left_id, "<="))
        edges.append((node_id, right_id, ">"))
    return node_id


def _node_label(node: TreeNode) -> str:
    if node.left is None or node.right is None:
        return f"leaf\ny={node.prediction}\nn={node.n_samples}"
    return (
        f"x{node.feature_index} <= {node.threshold:.2f}\n"
        f"imp={node.impurity:.3f}\nn={node.n_samples}"
    )


def plot_tree(
    model: DecisionTreeClassifier,
    path: Path,
    title: str = "Decision tree",
) -> None:
    """သစ်ပင် ဖွဲ့စည်းပုံကို ရှင်းလင်းစွာ ဆွဲသည်။"""
    if model.tree_ is None:
        raise RuntimeError("model has no tree — call fit() first")

    positions: dict[int, tuple[float, float]] = {}
    edges: list[tuple[int, int, str]] = []
    node_list: list[TreeNode] = []
    node_id_counter = [0]

    def collect(node: TreeNode) -> None:
        node_list.append(node)
        if node.left is not None:
            collect(node.left)
        if node.right is not None:
            collect(node.right)

    collect(model.tree_)
    _layout_tree(model.tree_, 0, 0.0, 1.0, positions, edges, node_id_counter)

    # depth အလိုက် figure အရွယ် ချိန်
    width = max(8.0, 1.6 * (model.n_leaves_ + 1))
    height = max(5.0, 1.2 * (model.depth_ + 2))
    figure, axes = plt.subplots(figsize=(width, height))

    for parent_id, child_id, _side in edges:
        x0, y0 = positions[parent_id]
        x1, y1 = positions[child_id]
        axes.plot([x0, x1], [y0, y1], color="#64748b", linewidth=1.2, zorder=1)

    for node_id, node in enumerate(node_list):
        x_coord, y_coord = positions[node_id]
        is_leaf = node.left is None or node.right is None
        face = (
            _color_for_class(node.prediction or 0)
            if is_leaf
            else "#f8fafc"
        )
        axes.scatter(
            [x_coord],
            [y_coord],
            s=900,
            c=face,
            edgecolors="#0f172a",
            linewidths=1.0,
            zorder=2,
            alpha=0.95 if is_leaf else 1.0,
        )
        axes.text(
            x_coord,
            y_coord,
            _node_label(node),
            ha="center",
            va="center",
            fontsize=7,
            color="white" if is_leaf else "#0f172a",
            zorder=3,
        )

    axes.set_title(title)
    axes.axis("off")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
