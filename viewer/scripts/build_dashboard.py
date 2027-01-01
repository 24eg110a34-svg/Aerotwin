from __future__ import annotations

import base64
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "viewer" / "scripts" / "dashboard_template.html"
OUTPUT = ROOT / "viewer" / "aerotwin_dashboard.html"


def _load_json(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _load_log(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "phase": row["phase"],
                    "step": int(float(row["step"])),
                    "total": float(row["total"]),
                    "pde_loss": float(row["pde_loss"]),
                    "ic_loss": float(row["ic_loss"]),
                    "bc_loss": float(row["bc_loss"]),
                    "data_loss": float(row["data_loss"]),
                    "elapsed_s": float(row.get("elapsed_s") or 0.0),
                }
            )
    return rows


def _image_data_uri(path: Path) -> str | None:
    if not path.is_file():
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def _thermal_field() -> dict:
    payload = _load_json(ROOT / "viewer" / "public" / "pinn_surface_heatmap.json", {})
    if not payload:
        return {}
    meta = payload.get("metadata", {})
    positions = np.asarray(payload.get("positions", []), dtype=float).reshape(-1, 3)
    if positions.size == 0:
        return {}
    x_raw = positions[:, 0]
    y_norm = positions[:, 1]
    radius = np.sqrt(positions[:, 1] ** 2 + positions[:, 2] ** 2)
    u = ((x_raw - x_raw.min()) / max(float(x_raw.max() - x_raw.min()), 1e-12)).astype(np.float32)
    v = ((radius - radius.min()) / max(float(radius.max() - radius.min()), 1e-12)).astype(np.float32)
    chord_bins = 28
    span_bins = 40
    cu = ((np.arange(chord_bins) + 0.5) / chord_bins).astype(np.float32)[:, None]
    cv = ((np.arange(span_bins) + 0.5) / span_bins).astype(np.float32)[:, None]
    sigma = 0.055
    weights = np.exp(-((cv - v[None, :]) ** 2)[:, None, :] / (2.0 * sigma * sigma))
    weights = weights * np.exp(-((cu - u[None, :]) ** 2)[None, :, :] / (2.0 * sigma * sigma))
    weights += 1e-9
    weights /= weights.sum(axis=2, keepdims=True)
    kernel = weights.reshape(chord_bins * span_bins, positions.shape[0])
    slice_mask = np.abs(y_norm) < 0.045
    frames = []
    slice_frames = []
    for frame in payload.get("frames", []):
        temps = np.asarray(frame.get("temperatures_k", []), dtype=float)
        if temps.size != positions.shape[0]:
            continue
        grid = kernel @ temps.astype(np.float32)
        frames.append(
            {
                "time_s": round(float(frame.get("time_s", 0.0)), 6),
                "min_k": round(float(temps.min()), 2),
                "max_k": round(float(temps.max()), 2),
                "grid": [round(float(value), 2) for value in grid],
            }
        )
        if slice_mask.any():
            slice_t = temps[slice_mask]
            slice_frames.append(
                {
                    "time_s": round(float(frame.get("time_s", 0.0)), 6),
                    "min_k": round(float(slice_t.min()), 2),
                    "max_k": round(float(slice_t.max()), 2),
                }
            )
    return {
        "source": "viewer/public/pinn_surface_heatmap.json",
        "global_min_k": float(meta.get("min_temperature_k", 0.0)),
        "global_max_k": float(meta.get("max_temperature_k", 1.0)),
        "chord_bins": chord_bins,
        "span_bins": span_bins,
        "frames": frames,
        "slice_frames": slice_frames,
        "slice_points": int(slice_mask.sum()),
        "mesh": {
            "vertices": meta.get("vertices"),
            "triangles": meta.get("triangles"),
            "time_frames": meta.get("time_frames"),
            "time_start_s": meta.get("time_start_s"),
            "time_end_s": meta.get("time_end_s"),
            "checkpoint": meta.get("checkpoint"),
            "data_limited": meta.get("data_limited"),
            "prediction_validated": meta.get("prediction_validated"),
        },
    }


def build_data() -> dict:
    summary = _load_json(ROOT / "outputs" / "logs" / "train_summary.json", {})
    diagnostics = _load_json(ROOT / "outputs" / "logs" / "diagnostics_summary.json", {})
    surface = _load_json(
        ROOT / "data" / "processed" / "pinn_surface_temperature_summary.json", {}
    )
    baseline_summary = _load_json(
        ROOT / "outputs" / "runs" / "baseline" / "train_summary.json", {}
    )
    baseline_diag = _load_json(
        ROOT / "outputs" / "runs" / "baseline" / "diagnostics_summary.json", {}
    )
    manifest = _load_json(ROOT / "outputs" / "runs" / "baseline" / "manifest.json", {})
    ablations = {}
    for name in ("a", "b", "c"):
        meta = _load_json(ROOT / "outputs" / "runs" / f"ablation_{name}" / "run_meta.json")
        if meta:
            ablations[name] = meta
    comparison_path = ROOT / "outputs" / "runs" / "week3_comparison.md"
    comparison_md = (
        comparison_path.read_text(encoding="utf-8") if comparison_path.is_file() else ""
    )
    geometry_csv = ROOT / "data" / "processed" / "hpt_geometry_xyz.csv"
    surface_points = None
    if geometry_csv.is_file():
        with geometry_csv.open("r", encoding="utf-8") as handle:
            surface_points = max(0, sum(1 for _ in handle) - 1)

    return {
        "generated_by": "viewer/scripts/build_dashboard.py",
        "build_commit": _git_commit(),
        "active_run": summary,
        "active_log": _load_log(ROOT / "outputs" / "logs" / "train_log.csv"),
        "diagnostics": diagnostics,
        "surface": surface,
        "thermal": _thermal_field(),
        "baseline_summary": baseline_summary,
        "baseline_diagnostics": baseline_diag,
        "manifest": manifest,
        "ablations": ablations,
        "comparison_md": comparison_md,
        "surface_points": surface_points,
        "images": {
            "loss_curve": _image_data_uri(
                ROOT / "outputs" / "plots" / "train_loss_curve.png"
            ),
            "loss_components": _image_data_uri(
                ROOT / "outputs" / "plots" / "loss_components.png"
            ),
            "residual_slice": _image_data_uri(
                ROOT / "outputs" / "plots" / "pde_residual_slice.png"
            ),
        },
    }


def main() -> int:
    template = TEMPLATE.read_text(encoding="utf-8")
    data = build_data()
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace(
        "</", "<\\/"
    )
    html = template.replace("/*__AEROTWIN_DATA__*/", f"window.AERO_DATA = {payload};")
    OUTPUT.write_text(html, encoding="utf-8")
    size_mb = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUTPUT.relative_to(ROOT).as_posix()} ({size_mb:.2f} MB)")
    print(
        "active run:",
        data["active_run"].get("git_commit"),
        "ablations:",
        sorted(data["ablations"]),
    )
    print("comparison md:", "present" if data["comparison_md"] else "missing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
