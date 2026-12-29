"""Train pilot guard candidates with unseen dataset folds.

Outer folds: train 21 datasets, test 7 unseen datasets.
Inner out of fold predictions inside outer train are saved for
calibration and threshold choice. Locked datasets are absent.
Candidates: logistic, histogram gradient boosting, random forest,
simple curve extrapolation score.
"""

import csv
import math
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = PROJECT_ROOT / "2_data" / "prepared" / "checkpoint_features.csv"
OUTPUT_PATH = PROJECT_ROOT / "2_data" / "prepared" / "pilot_predictions.csv"

NUMERIC_FEATURES = [
    "checkpoint_epoch", "checkpoint_fraction", "val_accuracy_percent",
    "best_val_accuracy_percent", "train_accuracy_percent",
    "train_val_gap_percent", "val_cross_entropy", "train_loss",
    "learning_rate", "elapsed_seconds", "seconds_per_epoch",
    "val_slope_all", "val_slope_recent", "val_improvement_from_epoch_1",
    "val_volatility", "train_loss_slope_recent", "peer_percentile",
    "gap_to_best_peer_percent", "gap_to_median_peer_percent",
]


def parse_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def build_encoder(train_rows):
    # Numeric config columns stay numeric. Text config columns one hot.
    config_columns = [key for key in train_rows[0] if key.startswith("config_")]
    numeric_config = []
    categories = {}
    for column in config_columns:
        values = [row[column] for row in train_rows]
        numeric_count = sum(parse_float(value) is not None for value in values)
        if numeric_count >= 0.95 * len(values):
            numeric_config.append(column)
        else:
            counts = {}
            for value in values:
                counts[value] = counts.get(value, 0) + 1
            categories[column] = [
                value for value, _ in sorted(
                    counts.items(), key=lambda item: -item[1]
                )[:20]
            ]
    return numeric_config, categories


def encode(rows, numeric_config, categories, np):
    # Same feature order for train and test. Unknown category is all zero.
    matrix = []
    for row in rows:
        values = []
        for column in NUMERIC_FEATURES + numeric_config:
            number = parse_float(row[column])
            values.append(np.nan if number is None else number)
        for column, options in categories.items():
            values.extend(1.0 if row[column] == option else 0.0 for option in options)
        matrix.append(values)
    return np.array(matrix, dtype=float)


def make_model(name):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced"),
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=0.1, random_state=42,
        )
    if name == "random_forest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=200, max_depth=12, min_samples_leaf=5,
                class_weight="balanced_subsample", n_jobs=-1, random_state=42,
            ),
        )
    raise ValueError(name)


def curve_scores(rows, np):
    # Simple extrapolation, then peer percentile inside dataset checkpoint.
    predicted = []
    for row in rows:
        checkpoint = int(row["checkpoint_epoch"])
        value = float(row["val_accuracy_percent"]) + float(
            row["val_slope_recent"]
        ) * (50 - checkpoint)
        predicted.append(min(100.0, max(0.0, value)))
    predicted = np.array(predicted)
    scores = np.zeros(len(rows))
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault((row["dataset"], row["checkpoint_epoch"]), []).append(index)
    for indices in groups.values():
        values = predicted[indices]
        order = np.argsort(values)
        ranks = np.empty(len(indices))
        ranks[order] = np.arange(len(indices))
        scores[indices] = ranks / max(len(indices) - 1, 1)
    return scores


def predict_candidate(name, train_rows, test_rows, np):
    if name == "curve_extrapolation":
        return curve_scores(test_rows, np)
    numeric_config, categories = build_encoder(train_rows)
    x_train = encode(train_rows, numeric_config, categories, np)
    x_test = encode(test_rows, numeric_config, categories, np)
    y_train = np.array([int(row["good_run"]) for row in train_rows])
    model = make_model(name)
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1]


def main():
    start = time.time()
    try:
        import numpy as np
        import sklearn  # noqa: F401
    except ImportError as error:
        print(f"STOP: missing package {error.name}. Ask Leo before installing.")
        return

    with FEATURES_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 168000:
        raise ValueError(f"Feature rows {len(rows)} expected 168000")

    candidates = [
        "logistic", "hist_gradient_boosting", "random_forest",
        "curve_extrapolation",
    ]
    output = []
    for outer_fold in range(4):
        outer_train = [row for row in rows if int(row["fold"]) != outer_fold]
        outer_test = [row for row in rows if int(row["fold"]) == outer_fold]
        inner_folds = [fold for fold in range(4) if fold != outer_fold]
        for candidate in candidates:
            # Inner out of fold predictions choose calibration and thresholds.
            for inner_fold in inner_folds:
                inner_train = [
                    row for row in outer_train if int(row["fold"]) != inner_fold
                ]
                inner_test = [
                    row for row in outer_train if int(row["fold"]) == inner_fold
                ]
                probabilities = predict_candidate(
                    candidate, inner_train, inner_test, np
                )
                for row, probability in zip(inner_test, probabilities):
                    output.append(make_output(
                        candidate, outer_fold, "inner_oof", row, probability
                    ))
            probabilities = predict_candidate(
                candidate, outer_train, outer_test, np
            )
            for row, probability in zip(outer_test, probabilities):
                output.append(make_output(
                    candidate, outer_fold, "outer_test", row, probability
                ))
            print(f"Done outer fold {outer_fold} candidate {candidate}")

    fieldnames = list(output[0].keys())
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output)
    print("Pilot predictions summary")
    print("Rows:", len(output))
    print("Candidates:", candidates)
    print("Output:", OUTPUT_PATH)
    print("Seconds:", round(time.time() - start, 2))


def make_output(candidate, outer_fold, kind, row, probability):
    return {
        "candidate": candidate,
        "outer_fold": outer_fold,
        "kind": kind,
        "dataset": row["dataset"],
        "config_id": row["config_id"],
        "fold": row["fold"],
        "checkpoint_epoch": row["checkpoint_epoch"],
        "good_run": row["good_run"],
        "final_val_accuracy_percent": row["final_val_accuracy_percent"],
        "elapsed_seconds": row["elapsed_seconds"],
        "peer_percentile": row["peer_percentile"],
        "val_accuracy_percent": row["val_accuracy_percent"],
        "best_val_accuracy_percent": row["best_val_accuracy_percent"],
        "val_slope_recent": row["val_slope_recent"],
        "prob_good_raw": float(probability),
    }


if __name__ == "__main__":
    main()
