# Check LCBench zip without unzipping or training any model.
# Report schema, run counts, epoch lengths, missing values, runtime quality.

import hashlib
import json
import math
import time
import tracemalloc
import zipfile
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = PROJECT_ROOT / "2_data" / "original" / "data_2k_lw.zip"
EXPECTED_ZIP_BYTES = 339_058_687
EXPECTED_DATASETS = 35
EXPECTED_CONFIGS_PER_DATASET = 2000
EXPECTED_EPOCHS = 50

# Exact LCBench log tags.
# Test tags are checked for presence only, never used as features.
WANTED_LOG_TAGS = [
    "epoch",
    "time",
    "Train/loss",
    "Train/train_accuracy",
    "Train/val_accuracy",
    "Train/val_cross_entropy",
    "Train/test_result",
    "Train/test_cross_entropy",
    "Train/lr",
]


class InvalidNumberReader:
    # Replace Infinity and NaN tokens with null before strict JSON parsing.
    # Count replacements so data quality problem stays visible.
    def __init__(self, raw):
        self.raw = raw
        self.buffer = b""
        self.output = b""
        self.eof = False
        self.replacements = 0

    def read(self, size=-1):
        if size is None or size < 0:
            size = 1024 * 1024
        while len(self.output) < size and not self.eof:
            chunk = self.raw.read(1024 * 1024)
            if not chunk:
                self.eof = True
                data, self.buffer = self.buffer, b""
            else:
                self.buffer += chunk
                if len(self.buffer) <= 16:
                    continue
                data, self.buffer = self.buffer[:-16], self.buffer[-16:]
                # Hold back a partial invalid-number token at data end.
                for token in (b"-Infinity", b"Infinity", b"NaN"):
                    for keep in range(1, len(token)):
                        if data.endswith(token[:keep]):
                            data, self.buffer = data[:-keep], data[-keep:] + self.buffer
                            break
            for token in (b"-Infinity", b"Infinity", b"NaN"):
                self.replacements += data.count(token)
                data = data.replace(token, b"null")
            self.output += data
        result, self.output = self.output[:size], self.output[size:]
        return result


def sha256_file(path):
    # Read file in chunks so memory stays small.
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_bad_number(value):
    # Flag missing, non numeric, NaN, and infinite values.
    return (
        value is None
        or isinstance(value, bool)
        or not isinstance(value, (int, float))
        or math.isnan(float(value))
        or math.isinf(float(value))
    )


def check_run(run):
    # Return counts for one run without keeping the run in memory.
    result = {
        "log_tags": [],
        "config_keys": [],
        "bad_lengths": Counter(),
        "bad_values": Counter(),
        "time_values": [],
        "epoch_first": None,
        "epoch_last": None,
        "final_validation_accuracy": None,
        "final_tag_matches_last_epoch": None,
    }
    if not isinstance(run, dict):
        result["bad_values"]["run_not_dict"] += 1
        return result

    log = run.get("log")
    config = run.get("config")
    if isinstance(log, dict):
        result["log_tags"] = sorted(log.keys())
    if isinstance(config, dict):
        result["config_keys"] = sorted(config.keys())
    if not isinstance(log, dict):
        result["bad_values"]["log_missing_or_not_dict"] += 1
        return result

    for tag in WANTED_LOG_TAGS:
        values = log.get(tag)
        if not isinstance(values, list):
            result["bad_lengths"][tag + ":missing_or_not_list"] += 1
            continue
        if len(values) != EXPECTED_EPOCHS:
            result["bad_lengths"][tag + ":length_" + str(len(values))] += 1
        bad_count = sum(1 for value in values if is_bad_number(value))
        if bad_count:
            result["bad_values"][tag] += bad_count

    epoch = log.get("epoch")
    if isinstance(epoch, list) and epoch:
        if not is_bad_number(epoch[0]):
            result["epoch_first"] = float(epoch[0])
        if not is_bad_number(epoch[-1]):
            result["epoch_last"] = float(epoch[-1])

    time_values = log.get("time")
    if isinstance(time_values, list):
        result["time_values"] = [
            float(value) for value in time_values if not is_bad_number(value)
        ]

    validation_accuracy = log.get("Train/val_accuracy")
    if isinstance(validation_accuracy, list) and validation_accuracy:
        last_value = validation_accuracy[-1]
        if not is_bad_number(last_value):
            result["final_validation_accuracy"] = float(last_value)

    final_tag = log.get("final_val_accuracy")
    if result["final_validation_accuracy"] is not None and not is_bad_number(final_tag):
        result["final_tag_matches_last_epoch"] = (
            abs(float(final_tag) - result["final_validation_accuracy"]) < 1e-9
        )
    return result


def main():
    start = time.time()
    tracemalloc.start()

    print("Data check: Training Run Kill Guard")
    print("Zip:", ZIP_PATH)
    if not ZIP_PATH.exists():
        raise FileNotFoundError("Zip not found: " + str(ZIP_PATH))

    zip_bytes = ZIP_PATH.stat().st_size
    print("Zip bytes:", zip_bytes)
    print("Expected zip bytes:", EXPECTED_ZIP_BYTES)
    print("Size match:", zip_bytes == EXPECTED_ZIP_BYTES)
    print("SHA256:", sha256_file(ZIP_PATH))

    try:
        import ijson
    except ImportError:
        print("STOP: ijson is not installed.")
        print("Reason: JSON inside zip is large. Full load is not approved in B3.")
        print("Next: ask Leo before installing ijson or changing parse plan.")
        return

    with zipfile.ZipFile(ZIP_PATH) as archive:
        members = archive.infolist()
        print("Zip members:", len(members))
        for member in members:
            print("-", member.filename, member.file_size, "bytes uncompressed")

        json_members = [m for m in members if m.filename.endswith(".json")]
        if len(json_members) != 1:
            raise ValueError("Expected exactly one JSON member in zip")
        json_member = json_members[0]

        dataset_count = 0
        total_runs = 0
        bad_lengths = Counter()
        bad_values = Counter()
        log_tag_sets = Counter()
        config_key_sets = Counter()
        epoch_first_values = Counter()
        epoch_last_values = Counter()
        time_min = None
        time_max = None
        time_negative = 0
        time_zero = 0
        time_not_increasing_runs = 0
        final_accuracy_missing = 0
        final_tag_mismatch = 0
        final_tag_checked = 0
        dataset_summaries = []

        with archive.open(json_member) as raw:
            # Stream top level dataset by dataset.
            # use_float avoids Decimal values from ijson default parsing.
            reader = InvalidNumberReader(raw)
            for dataset_name, dataset_runs in ijson.kvitems(
                reader, "", use_float=True
            ):
                dataset_count += 1
                if not isinstance(dataset_runs, dict):
                    print("STOP: dataset value is not dict:", dataset_name)
                    continue

                config_ids = list(dataset_runs.keys())
                total_runs += len(config_ids)
                dataset_bad_lengths = Counter()
                dataset_bad_values = Counter()
                dataset_final_missing = 0

                for config_id in config_ids:
                    checked = check_run(dataset_runs[config_id])
                    log_tag_sets[tuple(checked["log_tags"])] += 1
                    config_key_sets[tuple(checked["config_keys"])] += 1
                    bad_lengths.update(checked["bad_lengths"])
                    bad_values.update(checked["bad_values"])
                    dataset_bad_lengths.update(checked["bad_lengths"])
                    dataset_bad_values.update(checked["bad_values"])
                    epoch_first_values[checked["epoch_first"]] += 1
                    epoch_last_values[checked["epoch_last"]] += 1

                    values = checked["time_values"]
                    if any(values[i] <= values[i - 1] for i in range(1, len(values))):
                        time_not_increasing_runs += 1
                    for value in values:
                        time_min = value if time_min is None else min(time_min, value)
                        time_max = value if time_max is None else max(time_max, value)
                        if value < 0:
                            time_negative += 1
                        if value == 0:
                            time_zero += 1

                    if checked["final_validation_accuracy"] is None:
                        final_accuracy_missing += 1
                        dataset_final_missing += 1
                    if checked["final_tag_matches_last_epoch"] is not None:
                        final_tag_checked += 1
                        if not checked["final_tag_matches_last_epoch"]:
                            final_tag_mismatch += 1

                dataset_summaries.append(
                    {
                        "dataset": dataset_name,
                        "runs": len(config_ids),
                        "bad_length_kinds": len(dataset_bad_lengths),
                        "bad_value_kinds": len(dataset_bad_values),
                        "final_accuracy_missing": dataset_final_missing,
                    }
                )
                print(
                    "Dataset checked:",
                    dataset_name,
                    "runs",
                    len(config_ids),
                    "final accuracy missing",
                    dataset_final_missing,
                )

    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print("\nSummary")
    print("Datasets:", dataset_count, "expected", EXPECTED_DATASETS)
    print("Total runs:", total_runs)
    print("Expected runs:", EXPECTED_DATASETS * EXPECTED_CONFIGS_PER_DATASET)
    print("Log tag sets found:", len(log_tag_sets))
    for tags, count in log_tag_sets.most_common(3):
        print("Log tags count", count, list(tags))
    print("Config key sets found:", len(config_key_sets))
    for keys, count in config_key_sets.most_common(3):
        print("Config keys count", count, list(keys))
    print("Epoch first values:", dict(epoch_first_values))
    print("Epoch last values:", dict(epoch_last_values))
    print("Bad lengths:", dict(bad_lengths))
    print("Bad values:", dict(bad_values))
    print("Final validation accuracy missing:", final_accuracy_missing)
    print("Final tag checked:", final_tag_checked)
    print("Final tag mismatch:", final_tag_mismatch)
    print("Time min:", time_min)
    print("Time max:", time_max)
    print("Time negative count:", time_negative)
    print("Time zero count:", time_zero)
    print("Time not increasing runs:", time_not_increasing_runs)
    print("Infinity or NaN tokens replaced with null:", reader.replacements)
    print("Peak traced memory MB:", round(peak_memory / 1024 / 1024, 2))
    print("Seconds:", round(time.time() - start, 2))
    print("Dataset summaries JSON:")
    print(json.dumps(dataset_summaries, indent=2))


if __name__ == "__main__":
    main()
