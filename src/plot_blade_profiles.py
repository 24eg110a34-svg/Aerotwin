import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "processed" / "hpt_geometry.csv"
OUTPUT = ROOT / "outputs" / "stage1_rotor_profiles.svg"

profiles = defaultdict(list)

with SOURCE.open("r", newline="", encoding="utf-8-sig") as file:
    for row in csv.DictReader(file):
        if row["component"].strip().lower() == "rotor" and row["stage"].strip() == "1":
            profiles[row["profile"].strip()].append(
                (float(row["x"]), float(row["rtheta"]))
            )

if not profiles:
    raise SystemExit("No stage-one rotor profiles found.")

width, height = 900, 600
left, right, top, bottom = 80, 30, 60, 70

all_points = [point for points in profiles.values() for point in points]
x_min = min(point[0] for point in all_points)
x_max = max(point[0] for point in all_points)
y_min = min(point[1] for point in all_points)
y_max = max(point[1] for point in all_points)

def screen_x(x):
    return left + (x - x_min) / (x_max - x_min) * (width - left - right)

def screen_y(y):
    return height - bottom - (y - y_min) / (y_max - y_min) * (height - top - bottom)

colors = ["#2463eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"]

svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
    '<rect width="100%" height="100%" fill="white"/>',
    '<text x="450" y="30" text-anchor="middle" font-size="20">Stage 1 Rotor Profile Points</text>',
    f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="black"/>',
    f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="black"/>',
]

for index, (name, points) in enumerate(sorted(profiles.items())):
    color = colors[index % len(colors)]

    for x, y in points:
        svg.append(
            f'<circle cx="{screen_x(x):.2f}" cy="{screen_y(y):.2f}" '
            f'r="1" fill="{color}" opacity="0.6"/>'
        )

    first_x, first_y = points[0]
    last_x, last_y = points[-1]

    svg.append(
        f'<circle cx="{screen_x(first_x):.2f}" cy="{screen_y(first_y):.2f}" '
        f'r="4" fill="{color}"/>'
    )
    svg.append(
        f'<circle cx="{screen_x(last_x):.2f}" cy="{screen_y(last_y):.2f}" '
        f'r="4" fill="white" stroke="{color}" stroke-width="2"/>'
    )
    svg.append(
        f'<text x="{width-right-100}" y="{top+22*index}" '
        f'fill="{color}" font-size="15">Profile {name}</text>'
    )

svg.extend([
    f'<text x="{width/2}" y="{height-20}" text-anchor="middle">x (as stored)</text>',
    f'<text x="20" y="{height/2}" text-anchor="middle" '
    f'transform="rotate(-90 20 {height/2})">rtheta (as stored)</text>',
    '</svg>',
])

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text("\n".join(svg), encoding="utf-8")
print("Profiles plotted:", len(profiles))
print("Saved:", OUTPUT)