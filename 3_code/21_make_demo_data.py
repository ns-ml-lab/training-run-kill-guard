"""Build the small demo data file for the public app.

The app normally reads the full prepared feature table
(168,000 rows, about 100 MB), which stays out of Git. For
the public demo, this script keeps every run from three
development datasets and writes demo/example_runs.csv:

- APSFailure: holds known Kill, Check, and Continue
  examples.
- christine: the hardest development dataset in error
  analysis, kept so the demo is not cherry picked.
- phoneme: an ordinary fold 0 dataset.

Every column is kept, so the app scores these rows with
the exact same code as the full table.
"""

import csv
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES_PATH = PROJECT_ROOT / "2_data" / "prepared" / "model_features.csv"
OUT_PATH = PROJECT_ROOT / "demo" / "example_runs.csv"
KEEP_DATASETS = {"APSFailure", "christine", "phoneme"}


def main():
    start = time.time()
    print("Phase 1 of 2: read full feature table, keep demo datasets",
          flush=True)
    kept = 0
    total = 0
    with FEATURES_PATH.open(newline="", encoding="utf-8") as handle, \
            OUT_PATH.open("w", newline="", encoding="utf-8") as out:
        reader = csv.DictReader(handle)
        writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            total += 1
            if row["dataset"] in KEEP_DATASETS:
                writer.writerow(row)
                kept += 1
    print(f"Rows kept: {kept} of {total}", flush=True)
    print("Phase 2 of 2: report", flush=True)
    size_mb = OUT_PATH.stat().st_size / 1_000_000
    print(f"Wrote {OUT_PATH} at {size_mb:.1f} MB", flush=True)
    print("Seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
