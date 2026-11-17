"""Synthetic multi-class classification ဒေတာ ထုတ် / CSV သိမ်း / ဖတ်။

အမှတ်ပုံစံ —
  features = [x0, x1]   # 2D (သို့မဟုတ် [x0, x1, ...])
  label    = class_id   # 0, 1, 2, …

Gaussian blobs —
  class တိုင်းအတွက် center တစ်ခု + Normal noise
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

from config import (
    CLUSTER_STD,
    DATASET_DIR,
    FEATURE_SCALE,
    N_CLASSES,
    N_FEATURES,
    N_SAMPLES,
    SEED,
    TEST_RATIO,
)

CLASSIFICATION_CSV = "classification.csv"
META_CSV = "meta.csv"


def _class_centers(
    n_classes: int,
    n_features: int,
    scale: float,
) -> list[list[float]]:
    """class center များကို စက်ဝိုင်းပေါ်တွင် ညီညီ ချထားသည်။"""
    centers: list[list[float]] = []
    for class_index in range(n_classes):
        angle = (2.0 * math.pi * class_index) / n_classes
        center: list[float] = []
        for feature_index in range(n_features):
            if feature_index == 0:
                center.append(scale * math.cos(angle))
            elif feature_index == 1:
                center.append(scale * math.sin(angle))
            else:
                # 2D အထက် feature များ — အနည်းငယ် ခွဲ
                center.append(scale * 0.3 * ((class_index + feature_index) % 3 - 1))
        centers.append(center)
    return centers


def generate_classification(
    n_samples: int = N_SAMPLES,
    n_features: int = N_FEATURES,
    n_classes: int = N_CLASSES,
    cluster_std: float = CLUSTER_STD,
    feature_scale: float = FEATURE_SCALE,
    seed: int = SEED,
) -> tuple[list[list[float]], list[int], list[list[float]]]:
    """Gaussian blob classification ဒေတာ ထုတ်သည်။

    ပြန်ပေး —
      features  — feature vector များ
      labels    — class id များ (int)
      centers   — စစ်မှန် class center များ
    """
    if n_samples < n_classes:
        raise ValueError("n_samples must be >= n_classes")
    if n_classes < 2:
        raise ValueError("n_classes must be >= 2")

    random_generator = random.Random(seed)
    centers = _class_centers(n_classes, n_features, feature_scale)

    # class တိုင်းကို ညီနီးပါး ခွဲပေး
    base_count = n_samples // n_classes
    remainder = n_samples % n_classes
    counts = [
        base_count + (1 if class_index < remainder else 0)
        for class_index in range(n_classes)
    ]

    features: list[list[float]] = []
    labels: list[int] = []

    for class_index in range(n_classes):
        for _sample_index in range(counts[class_index]):
            feature_vector: list[float] = []
            for feature_index in range(n_features):
                feature_vector.append(
                    centers[class_index][feature_index]
                    + random_generator.gauss(0.0, cluster_std)
                )
            features.append(feature_vector)
            labels.append(class_index)

    # shuffle — class အစဉ်အတိုင်း မထား
    order = list(range(len(features)))
    random_generator.shuffle(order)
    features = [features[index] for index in order]
    labels = [labels[index] for index in order]

    return features, labels, centers


def train_test_split(
    features: list[list[float]],
    labels: list[int],
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
) -> tuple[list[list[float]], list[int], list[list[float]], list[int]]:
    """ကျပန်း shuffle ပြီး train / test ခွဲသည်။"""
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1")

    random_generator = random.Random(seed)
    order = list(range(len(features)))
    random_generator.shuffle(order)

    test_count = max(1, int(round(len(features) * test_ratio)))
    test_indices = set(order[:test_count])

    train_features: list[list[float]] = []
    train_labels: list[int] = []
    test_features: list[list[float]] = []
    test_labels: list[int] = []

    for sample_index in range(len(features)):
        if sample_index in test_indices:
            test_features.append(features[sample_index])
            test_labels.append(labels[sample_index])
        else:
            train_features.append(features[sample_index])
            train_labels.append(labels[sample_index])

    return train_features, train_labels, test_features, test_labels


def _feature_header(n_features: int) -> list[str]:
    """CSV header — x0,x1,... + label။"""
    column_names = [f"x{feature_index}" for feature_index in range(n_features)]
    column_names.append("label")
    return column_names


def save_dataset(
    features: list[list[float]],
    labels: list[int],
    centers: list[list[float]],
    path: Path | None = None,
) -> Path:
    """features+label → classification.csv၊ centers → meta.csv။"""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (DATASET_DIR / CLASSIFICATION_CSV)
    meta_path = path.with_name(META_CSV)

    n_features = len(features[0])

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(_feature_header(n_features))
        for sample_index in range(len(features)):
            data_row = [f"{value:.6f}" for value in features[sample_index]]
            data_row.append(str(int(labels[sample_index])))
            writer.writerow(data_row)

    with meta_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        header = [f"c{feature_index}" for feature_index in range(n_features)]
        header.append("class")
        writer.writerow(header)
        for class_index, center in enumerate(centers):
            row = [f"{value:.6f}" for value in center]
            row.append(str(class_index))
            writer.writerow(row)

    return path


def load_dataset(
    path: Path | None = None,
) -> tuple[list[list[float]], list[int], list[list[float]]]:
    """CSV နှစ်ဖိုင်မှ (features, labels, centers) ပြန်ဖတ်သည်။"""
    path = path or (DATASET_DIR / CLASSIFICATION_CSV)
    meta_path = path.with_name(META_CSV)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Run `make data` first.")
    if not meta_path.exists():
        raise FileNotFoundError(f"Meta not found: {meta_path}. Run `make data` first.")

    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    if len(rows) < 2:
        raise ValueError(f"Dataset is empty: {path}")

    features: list[list[float]] = []
    labels: list[int] = []
    for data_row in rows[1:]:
        features.append([float(cell_value) for cell_value in data_row[:-1]])
        labels.append(int(float(data_row[-1])))

    with meta_path.open(encoding="utf-8", newline="") as file:
        meta_rows = list(csv.reader(file))
    if len(meta_rows) < 2:
        raise ValueError(f"Meta file is empty: {meta_path}")

    centers: list[list[float]] = []
    for meta_row in meta_rows[1:]:
        centers.append([float(cell_value) for cell_value in meta_row[:-1]])

    return features, labels, centers


def ensure_dataset(
    force: bool = False,
    **kwargs,
) -> tuple[list[list[float]], list[int], list[list[float]]]:
    """CSV ရှိပြီး force=False → ဖတ်; မဟုတ်ရင် ထုတ်ပြီး သိမ်း။"""
    path = DATASET_DIR / CLASSIFICATION_CSV
    meta_path = DATASET_DIR / META_CSV

    if path.exists() and meta_path.exists() and not force:
        return load_dataset(path)

    features, labels, centers = generate_classification(**kwargs)
    save_dataset(features, labels, centers, path)
    return features, labels, centers
