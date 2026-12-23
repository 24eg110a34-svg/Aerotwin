import csv
import random
from bisect import bisect_right
from pathlib import Path

folder = Path(r"C:\Aerotwin-ZIP-Backup\AeroTwin\data\raw\EEE-HPT-2_Stage\ads_results")

def load_profile(name):
    with (folder / name).open(encoding="utf-8-sig") as file:
        return sorted(
            (float(row["# x"]), float(row["r"]))
            for row in csv.DictReader(file)
        )

def radius_at(profile, x):
    i = bisect_right(profile, (x, float("inf")))
    i = max(1, min(i, len(profile) - 1))
    x0, r0 = profile[i - 1]
    x1, r1 = profile[i]
    if x0 == x1:
        return r0
    return r0 + (r1 - r0) * (x - x0) / (x1 - x0)

hub = load_profile("hub.csv")
shroud = load_profile("shroud.csv")

start = max(hub[0][0], shroud[0][0])
end = min(hub[-1][0], shroud[-1][0])

random.seed(42)
count = 0

with open("data/processed/interior_candidates.csv",
          "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["x", "r"])

    for _ in range(100):
        x = random.uniform(start, end)
        inner = radius_at(hub, x)
        outer = radius_at(shroud, x)

        if inner < outer:
            r = random.uniform(inner, outer)
            writer.writerow([x, r])
            count += 1

print("Saved", count, "interior candidates")