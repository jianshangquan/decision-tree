"""Pure Python list များဖြင့် Decision Tree Classifier (NumPy / sklearn မသုံး)။

CART-style binary tree —
  node တိုင်းတွင် feature တစ်ခု + threshold တစ်ခုဖြင့် ခွဲ —
    left  ← feature[j] <= threshold
    right ← feature[j] >  threshold

Impurity —
  gini     = 1 − Σ p_c²
  entropy  = − Σ p_c log2(p_c)

Best split —
  information gain = parent_impurity − weighted child impurity
  အမြင့်ဆုံး gain ရသော (feature, threshold) ကို ရွေး
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class TreeNode:
    """သစ်ပင် node တစ်ခု — leaf သို့မဟုတ် split။"""

    # split (internal node)
    feature_index: int | None = None
    threshold: float | None = None
    left: TreeNode | None = None
    right: TreeNode | None = None

    # leaf
    prediction: int | None = None
    class_counts: dict[int, int] = field(default_factory=dict)
    n_samples: int = 0
    impurity: float = 0.0
    depth: int = 0


class DecisionTreeClassifier:
    """Gini / entropy ဖြင့် binary CART classification tree သင်ယူသည်။"""

    def __init__(
        self,
        max_depth: int = 5,
        min_samples_split: int = 4,
        min_samples_leaf: int = 2,
        criterion: str = "gini",
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be >= 2")
        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be >= 1")
        if criterion not in {"gini", "entropy"}:
            raise ValueError("criterion must be 'gini' or 'entropy'")

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion

        self.tree_: TreeNode | None = None
        self.n_features_: int = 0
        self.classes_: list[int] = []
        self.feature_importances_: list[float] = []
        self.n_leaves_: int = 0
        self.depth_: int = 0

    # ------------------------------------------------------------------ #
    # Impurity
    # ------------------------------------------------------------------ #

    def _class_counts(self, labels: list[int]) -> dict[int, int]:
        """label list မှ class → count dictionary။"""
        counts: dict[int, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        return counts

    def _impurity(self, labels: list[int]) -> float:
        """Gini သို့မဟုတ် entropy တွက်သည်။"""
        sample_count = len(labels)
        if sample_count == 0:
            return 0.0

        counts = self._class_counts(labels)
        if self.criterion == "gini":
            # gini = 1 − Σ p²
            score = 1.0
            for count in counts.values():
                probability = count / sample_count
                score -= probability * probability
            return score

        # entropy = − Σ p log2(p)
        score = 0.0
        for count in counts.values():
            if count == 0:
                continue
            probability = count / sample_count
            score -= probability * math.log2(probability)
        return score

    def _majority_class(self, labels: list[int]) -> int:
        """အများဆုံး class — tie ဖြစ်ရင် class id အငယ်ဆုံး။"""
        counts = self._class_counts(labels)
        best_label = min(counts.keys())
        best_count = counts[best_label]
        for label, count in counts.items():
            if count > best_count or (count == best_count and label < best_label):
                best_label = label
                best_count = count
        return best_label

    # ------------------------------------------------------------------ #
    # Split search
    # ------------------------------------------------------------------ #

    def _information_gain(
        self,
        parent_impurity: float,
        left_labels: list[int],
        right_labels: list[int],
    ) -> float:
        """parent impurity − weighted child impurity။"""
        total = len(left_labels) + len(right_labels)
        if total == 0:
            return 0.0
        weighted = (
            (len(left_labels) / total) * self._impurity(left_labels)
            + (len(right_labels) / total) * self._impurity(right_labels)
        )
        return parent_impurity - weighted

    def _best_split(
        self,
        features: list[list[float]],
        labels: list[int],
    ) -> tuple[int | None, float | None, float]:
        """အကောင်းဆုံး (feature_index, threshold, gain) ရှာသည်။

        threshold ကို feature တန်ဖိုး midpoints မှ စမ်းသည်
        (sorted unique values အကြား)။
        """
        n_samples = len(labels)
        n_features = len(features[0])
        parent_impurity = self._impurity(labels)

        best_gain = 0.0
        best_feature: int | None = None
        best_threshold: float | None = None

        for feature_index in range(n_features):
            # (value, label) တွဲပြီး value အလိုက် စဉ်
            paired = [
                (features[sample_index][feature_index], labels[sample_index])
                for sample_index in range(n_samples)
            ]
            paired.sort(key=lambda item: item[0])

            # unique midpoints သာ စမ်း — ထပ်နေသော တန်ဖိုး ကျော်
            for pair_index in range(1, n_samples):
                left_value = paired[pair_index - 1][0]
                right_value = paired[pair_index][0]
                if left_value == right_value:
                    continue

                threshold = (left_value + right_value) / 2.0

                left_labels = [label for value, label in paired if value <= threshold]
                right_labels = [label for value, label in paired if value > threshold]

                if (
                    len(left_labels) < self.min_samples_leaf
                    or len(right_labels) < self.min_samples_leaf
                ):
                    continue

                gain = self._information_gain(parent_impurity, left_labels, right_labels)
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_index
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    # ------------------------------------------------------------------ #
    # Build / predict
    # ------------------------------------------------------------------ #

    def _build_tree(
        self,
        features: list[list[float]],
        labels: list[int],
        depth: int,
        importance_gains: list[float],
    ) -> TreeNode:
        """recursive အားဖြင့် tree တည်ဆောက်သည်။"""
        counts = self._class_counts(labels)
        node = TreeNode(
            class_counts=counts,
            n_samples=len(labels),
            impurity=self._impurity(labels),
            depth=depth,
            prediction=self._majority_class(labels),
        )

        # stop conditions → leaf
        pure = len(counts) == 1
        too_deep = depth >= self.max_depth
        too_small = len(labels) < self.min_samples_split
        if pure or too_deep or too_small:
            self.n_leaves_ += 1
            self.depth_ = max(self.depth_, depth)
            return node

        feature_index, threshold, gain = self._best_split(features, labels)
        if feature_index is None or threshold is None or gain <= 0.0:
            self.n_leaves_ += 1
            self.depth_ = max(self.depth_, depth)
            return node

        left_features: list[list[float]] = []
        left_labels: list[int] = []
        right_features: list[list[float]] = []
        right_labels: list[int] = []

        for sample_index in range(len(features)):
            if features[sample_index][feature_index] <= threshold:
                left_features.append(features[sample_index])
                left_labels.append(labels[sample_index])
            else:
                right_features.append(features[sample_index])
                right_labels.append(labels[sample_index])

        # feature importance — split တိုင်း၏ gain × n_samples
        importance_gains[feature_index] += gain * len(labels)

        node.feature_index = feature_index
        node.threshold = threshold
        node.left = self._build_tree(
            left_features, left_labels, depth + 1, importance_gains
        )
        node.right = self._build_tree(
            right_features, right_labels, depth + 1, importance_gains
        )
        self.depth_ = max(self.depth_, depth)
        return node

    def fit(
        self,
        features: list[list[float]],
        labels: list[int],
    ) -> "DecisionTreeClassifier":
        """features / labels ပေါ်တွင် tree တည်ဆောက်သည်။"""
        if not features or not labels:
            raise ValueError("features and labels must be non-empty")
        if len(features) != len(labels):
            raise ValueError("features and labels must have the same length")

        n_features = len(features[0])
        for feature_row in features:
            if len(feature_row) != n_features:
                raise ValueError("all feature rows must have the same length")

        cleaned_features = [
            [float(value) for value in feature_row] for feature_row in features
        ]
        cleaned_labels = [int(label) for label in labels]

        self.n_features_ = n_features
        self.classes_ = sorted(set[int](cleaned_labels))
        self.n_leaves_ = 0
        self.depth_ = 0

        importance_gains = [0.0] * n_features
        self.tree_ = self._build_tree(
            cleaned_features, cleaned_labels, depth=0, importance_gains=importance_gains
        )

        total_importance = sum(importance_gains)
        if total_importance > 0.0:
            self.feature_importances_ = [
                gain / total_importance for gain in importance_gains
            ]
        else:
            self.feature_importances_ = [0.0] * n_features

        return self

    def _predict_one(self, feature_vector: list[float], node: TreeNode) -> int:
        """root မှ leaf အထိ ဆင်းပြီး class ခန့်မှန်းသည်။"""
        while node.left is not None and node.right is not None:
            assert node.feature_index is not None and node.threshold is not None
            if feature_vector[node.feature_index] <= node.threshold:
                node = node.left
            else:
                node = node.right
        assert node.prediction is not None
        return node.prediction

    def predict(self, features: list[list[float]]) -> list[int]:
        """သင်ယူပြီးသား tree ဖြင့် class ခန့်မှန်းသည်။"""
        if self.tree_ is None:
            raise RuntimeError("Call fit() before predict()")

        predictions: list[int] = []
        for feature_row in features:
            cleaned = [float(value) for value in feature_row]
            predictions.append(self._predict_one(cleaned, self.tree_))
        return predictions

    def score(self, features: list[list[float]], labels: list[int]) -> float:
        """accuracy = correct / total။"""
        predictions = self.predict(features)
        if not predictions:
            return 0.0
        correct = sum(
            1
            for sample_index in range(len(predictions))
            if predictions[sample_index] == int(labels[sample_index])
        )
        return correct / len(predictions)

    def export_rules(self, feature_names: list[str] | None = None) -> list[str]:
        """human-readable if/else rules စာရင်း။"""
        if self.tree_ is None:
            raise RuntimeError("Call fit() before export_rules()")

        names = feature_names or [
            f"x{feature_index}" for feature_index in range(self.n_features_)
        ]
        rules: list[str] = []

        def walk(node: TreeNode, path: list[str]) -> None:
            if node.left is None or node.right is None:
                condition = " AND ".join(path) if path else "TRUE"
                rules.append(f"IF {condition} THEN class={node.prediction}")
                return
            assert node.feature_index is not None and node.threshold is not None
            name = names[node.feature_index]
            walk(node.left, path + [f"{name} <= {node.threshold:.4f}"])
            walk(node.right, path + [f"{name} > {node.threshold:.4f}"])

        walk(self.tree_, [])
        return rules


def confusion_matrix(
    labels: list[int],
    predictions: list[int],
    classes: list[int] | None = None,
) -> list[list[int]]:
    """rows = true class, cols = predicted class။"""
    if classes is None:
        classes = sorted(set(labels) | set(predictions))
    index_of = {class_id: index for index, class_id in enumerate(classes)}
    matrix = [[0 for _ in classes] for _ in classes]
    for true_label, predicted_label in zip(labels, predictions):
        row = index_of[int(true_label)]
        col = index_of[int(predicted_label)]
        matrix[row][col] += 1
    return matrix


def accuracy_score(labels: list[int], predictions: list[int]) -> float:
    """correct / total။"""
    if not labels:
        return 0.0
    correct = sum(
        1
        for sample_index in range(len(labels))
        if int(labels[sample_index]) == int(predictions[sample_index])
    )
    return correct / len(labels)

