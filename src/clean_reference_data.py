import csv
import math
import sys
from pathlib import Path

if len(sys.argv) != 2:
    print("Please provide the path to your temperature CSV.")
    raise SystemExit

source = Path(sys.argv[1])

if not source.is_file():
    raise SystemExit("Temperature CSV file not found.")

columns = ["x", "y", "z", "t", "T"]
clean_rows = []
seen = set()
skipped = 0

with source.open(newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    if not all(c in (reader.fieldnames or []) for c in columns):
        raise SystemExit("CSV needs columns x, y, z, t, T.")

    for row in reader:
        try:
            values = tuple(float(row[c]) for c in columns)
        except (ValueError, TypeError):
            skipped += 1
            continue

        if not all(math.isfinite(v) for v in values):
            skipped += 1
            continue

        if values in seen:
            skipped += 1
            continue

        seen.add(values)
        clean_rows.append(values)

if not clean_rows:
    raise SystemExit("No valid temperature rows found.")

output = Path("data/processed/reference_data.csv")

with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(columns)
    writer.writerows(clean_rows)

print("Clean rows saved:", len(clean_rows))
print("Invalid or duplicate rows skipped:", skipped)
print("Saved to", output)