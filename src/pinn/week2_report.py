"""Build the Week 2 verification report.

Reads the saved training outputs, checks the exported viewer heatmap, runs the
two physics checks, and writes week2_report.json at the repo root.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "outputs" / "logs"
PLOT_DIR = ROOT / "outputs" / "plots"
CHECKPOINT_DIR = ROOT / "outputs" / "checkpoints"
HEATMAP_PATH = ROOT / "viewer" / "public" / "pinn_surface_heatmap.json"
REPORT_PATH = ROOT / "week2_report.json"


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _run_check(module: str) -> tuple[int, str]:
    result = subprocess.run(
        [sys.executable, "-m", module],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return result.returncode, result.stdout + result.stderr


def _parse_checks() -> dict:
    stage_code, stage_out = _run_check("src.pinn.stage3_check")
    auto_code, auto_out = _run_check("src.pinn.autograd_check")

    laplacian = re.search(r"max residual error ([0-9.eE+-]+)", stage_out)
    relative = re.search(r"exact solution:.*relative = ([0-9.eE+-]+)", auto_out)
    negative = re.search(r"negative control detected: (\w+)", auto_out)

    return {
        "stage3_check": {
            "command": "python -m src.pinn.stage3_check",
            "exit_code": stage_code,
            "passed": stage_code == 0 and "RESULT: PASS" in stage_out,
            "scaler_round_trip_ok": "scaler round trip OK" in stage_out,
            "laplacian_max_residual_error": float(laplacian.group(1)) if laplacian else None,
        },
        "autograd_check": {
            "command": "python -m src.pinn.autograd_check",
            "exit_code": auto_code,
            "passed": auto_code == 0 and "RESULT: PASS" in auto_out,
            "exact_solution_relative_error": float(relative.group(1)) if relative else None,
            "negative_control_detected": negative.group(1) == "True" if negative else False,
        },
    }


def _artifact(path: Path) -> dict:
    return {
        "path": _rel(path),
        "exists": path.is_file(),
        "bytes": path.stat().st_size if path.is_file() else None,
    }


def build_report() -> dict:
    summary = json.loads((LOG_DIR / "train_summary.json").read_text(encoding="utf-8"))
    with (LOG_DIR / "train_log.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        csv_columns = list(reader.fieldnames or [])
        csv_rows = sum(1 for _ in reader)
    heatmap = json.loads(HEATMAP_PATH.read_text(encoding="utf-8"))
    meta = heatmap.get("metadata", {})

    return {
        "week": 2,
        "pinn_temperature_training_ready": summary.get("pinn_temperature_training_ready", False),
        "loss_logging": {
            "console_fields": ["total", "pde_loss", "ic_loss", "bc_loss", "data_loss"],
            "csv_file": _rel(LOG_DIR / "train_log.csv"),
            "csv_columns": csv_columns,
            "csv_rows": csv_rows,
            "summary_file": _rel(LOG_DIR / "train_summary.json"),
            "data_loss_active": any(
                float(value) > 0.0
                for value in (
                    summary.get("initial_losses", {}).get("data_loss", 0.0),
                    summary.get("final_losses", {}).get("data_loss", 0.0),
                    summary.get("best_checkpoint_row", {}).get("data_loss", 0.0),
                )
            ),
            "loss_weights": summary.get("loss_weights", {}),
            "initial_losses": summary.get("initial_losses", {}),
            "final_losses": summary.get("final_losses", {}),
            "validation_losses": summary.get("validation_losses", {}),
            "best_total_loss": summary.get("best_total_loss"),
        },
        "training": {
            "adam_steps": summary.get("adam_steps"),
            "adam_steps_completed": summary.get("adam_steps_completed"),
            "lbfgs_iterations_requested": summary.get("lbfgs_iterations_requested"),
            "lbfgs_closure_calls": summary.get("lbfgs_closure_calls"),
            "lbfgs_status": summary.get("lbfgs_status"),
            "wall_time_s": summary.get("wall_time_s"),
            "best_checkpoint_row": summary.get("best_checkpoint_row"),
        },
        "data_reference": summary.get("data_reference", {}),
        "artifacts": [
            _artifact(LOG_DIR / "train_log.csv"),
            _artifact(LOG_DIR / "train_summary.json"),
            _artifact(PLOT_DIR / "train_loss_curve.png"),
            _artifact(PLOT_DIR / "pde_residual_slice.png"),
            _artifact(PLOT_DIR / "loss_components.png"),
            _artifact(CHECKPOINT_DIR / "final_model.pt"),
        ],
        "diagnostics": {
            "commands": [
                "python -m src.pinn.diagnostics",
                "python -m src.pinn.export_surface",
            ],
            "residual_slice_plot": _rel(PLOT_DIR / "pde_residual_slice.png"),
            "loss_components_plot": _rel(PLOT_DIR / "loss_components.png"),
        },
        "viewer_heatmap": {
            "file": _rel(HEATMAP_PATH),
            "metrics": {
                key: meta.get(key)
                for key in (
                    "vertices",
                    "triangles",
                    "time_frames",
                    "time_start_s",
                    "time_end_s",
                    "min_temperature_k",
                    "max_temperature_k",
                    "mean_temperature_k",
                    "data_limited",
                    "prediction_validated",
                )
            },
        },
        "checks": _parse_checks(),
        "limits": summary.get("limits", []),
        "next_steps": [
            "Extract real blade wall temperature and transient time before enabling the data loss term.",
            "Re-run python -m src.pinn.train, python -m src.pinn.diagnostics, python -m src.pinn.export_surface, and python -m src.pinn.week2_report after changes.",
        ],
    }


def main() -> None:
    report = build_report()
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {REPORT_PATH.relative_to(ROOT)}")
    print("pinn_temperature_training_ready =", report["pinn_temperature_training_ready"])
    print("stage3_check passed =", report["checks"]["stage3_check"]["passed"])
    print("autograd_check passed =", report["checks"]["autograd_check"]["passed"])


if __name__ == "__main__":
    main()
