"""Make checkpoint features for development datasets only.

Checkpoints are epochs 5, 10, and 15 of 50.
Only epochs up to checkpoint are used.
Locked test datasets are excluded from output.
Good run label is final validation accuracy in top 10 percent
inside same dataset. Accuracy stays in percent units.
"""

import csv
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREPARED_DIR = PROJECT_ROOT / "2_data" / "prepared"
RUNS_PATH = PREPARED_DIR / "runs.csv"
CURVES_PATH = PREPARED_DIR / "curves.npz"
OUTPUT_PATH = PREPARED_DIR / "checkpoint_features.csv"
CHECKPOINTS = [5, 10, 15]
TOTAL_EPOCHS = 50


def slope(values):
    # Simple change per epoch across available checkpoint window.
    if len(values) < 2:
        return 0.0
    return float((values[-1] - values[0]) / (len(values) - 1))


def main():
    start = time.time()
    try:
        import numpy as np
    except ImportError:
        print("STOP: numpy is not installed. Ask Leo before installing.")
        return

    with RUNS_PATH.open(newline="", encoding="utf-8") as handle:
        runs = list(csv.DictReader(handle))
    curves = np.load(CURVES_PATH)
    if len(runs) != 70000:
        raise ValueError(f"Runs {len(runs)} expected 70000")

    val_acc = curves["val_accuracy_percent"]
    train_acc = curves["train_accuracy_percent"]
    train_loss = curves["train_loss"]
    val_ce = curves["val_cross_entropy"]
    learning_rate = curves["learning_rate"]
    time_seconds = curves["time_seconds"]
    for name, values in [
        ("val_accuracy", val_acc), ("train_accuracy", train_acc),
        ("train_loss", train_loss), ("val_cross_entropy", val_ce),
        ("learning_rate", learning_rate), ("time_seconds", time_seconds),
    ]:
        if values.shape != (70000, 50):
            raise ValueError(f"{name} shape {values.shape} expected (70000, 50)")

    # Group row indices by dataset. Locked rows never enter output.
    by_dataset = {}
    for index, run in enumerate(runs):
        by_dataset.setdefault(run["dataset"], []).append(index)

    output_rows = []
    for dataset, indices in by_dataset.items():
        if runs[indices[0]]["split"] != "development":
            continue
        if len(indices) != 2000:
            raise ValueError(f"{dataset} runs {len(indices)} expected 2000")
        final_accuracy = np.array(
            [float(runs[i]["final_val_accuracy_percent"]) for i in indices]
        )
        # Exact top 10 percent: 200 good runs per dataset.
        # Ties at cutoff are broken by config id, not included extra.
        config_ids = np.array([int(runs[i]["config_id"]) for i in indices])
        order = np.lexsort((config_ids, -final_accuracy))
        good_label = np.zeros(len(indices), dtype=int)
        good_label[order[:200]] = 1

        for checkpoint in CHECKPOINTS:
            epoch_index = checkpoint - 1
            peer_val = val_acc[indices, epoch_index].astype(float)
            peer_best = float(np.nanmax(peer_val))
            peer_median = float(np.nanmedian(peer_val))
            order = np.argsort(peer_val)
            ranks = np.empty(len(indices), dtype=float)
            ranks[order] = np.arange(len(indices), dtype=float)
            peer_percentile = ranks / max(len(indices) - 1, 1)

            for local_index, row_index in enumerate(indices):
                run = runs[row_index]
                val_window = val_acc[row_index, :checkpoint].astype(float)
                loss_window = train_loss[row_index, :checkpoint].astype(float)
                recent_val = val_window[-3:]
                recent_loss = loss_window[-3:]
                current_val = float(val_window[-1])
                current_train = float(train_acc[row_index, epoch_index])
                elapsed = float(time_seconds[row_index, epoch_index])
                config = {
                    key: value
                    for key, value in run.items()
                    if key.startswith("config_")
                }
                output_rows.append(
                    {
                        "dataset": dataset,
                        "config_id": run["config_id"],
                        "fold": run["fold"],
                        "checkpoint_epoch": checkpoint,
                        "checkpoint_fraction": checkpoint / TOTAL_EPOCHS,
                        "good_run": int(good_label[local_index]),
                        "final_val_accuracy_percent": float(
                            final_accuracy[local_index]
                        ),
                        "val_accuracy_percent": current_val,
                        "best_val_accuracy_percent": float(np.nanmax(val_window)),
                        "train_accuracy_percent": current_train,
                        "train_val_gap_percent": current_train - current_val,
                        "val_cross_entropy": float(val_ce[row_index, epoch_index]),
                        "train_loss": float(train_loss[row_index, epoch_index]),
                        "learning_rate": float(
                            learning_rate[row_index, epoch_index]
                        ),
                        "elapsed_seconds": elapsed,
                        "seconds_per_epoch": elapsed / checkpoint,
                        "val_slope_all": slope(val_window),
                        "val_slope_recent": slope(recent_val),
                        "val_improvement_from_epoch_1": float(
                            val_window[-1] - val_window[0]
                        ),
                        "val_volatility": float(np.nanstd(np.diff(val_window)))
                        if checkpoint > 1 else 0.0,
                        "train_loss_slope_recent": slope(recent_loss),
                        "peer_percentile": float(peer_percentile[local_index]),
                        "gap_to_best_peer_percent": peer_best - current_val,
                        "gap_to_median_peer_percent": current_val - peer_median,
                        **config,
                    }
                )

    expected_rows = 28 * 2000 * len(CHECKPOINTS)
    if len(output_rows) != expected_rows:
        raise ValueError(f"Output rows {len(output_rows)} expected {expected_rows}")

    fieldnames = list(output_rows[0].keys())
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    good_rate = sum(row["good_run"] for row in output_rows) / len(output_rows)
    print("Checkpoint features summary")
    print("Development datasets: 28")
    print("Locked datasets excluded: 7")
    print("Rows:", len(output_rows))
    print("Checkpoints:", CHECKPOINTS)
    print("Good run rate:", round(good_rate, 4))
    print("Output:", OUTPUT_PATH)
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
