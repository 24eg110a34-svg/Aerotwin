"""Re-run the Week 3 winning ablation config through the full pipeline.

Steps: train -> diagnostics -> export_surface -> week2_report -> baseline
manifest refresh -> week3_comparison.md -> dashboard rebuild.

Run from the repo root:
    python scripts/run_week3_winner.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def _run(args: list[str]) -> None:
    print("+", " ".join(args), flush=True)
    result = subprocess.run(args, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f"command failed with exit code {result.returncode}: {args}")


def _winner() -> tuple[str, dict]:
    metas = {}
    for name in ("a", "b", "c"):
        path = ROOT / "outputs" / "runs" / f"ablation_{name}" / "run_meta.json"
        if path.is_file():
            metas[name] = json.loads(path.read_text(encoding="utf-8"))
    if not metas:
        raise SystemExit("No ablation run_meta.json files found.")
    name = min(metas, key=lambda key: float(metas[key]["best_total_loss"]))
    return name, metas[name]


def _train_args(config: dict) -> list[str]:
    args = [
        PY,
        "-m",
        "src.pinn.train",
        "--n-interior",
        str(config["n_interior"]),
        "--n-initial",
        str(config["n_initial"]),
        "--n-boundary",
        str(config["n_boundary"]),
        "--resample-every",
        str(config["resample_every"]),
        "--adam-steps",
        str(config["adam_steps"]),
        "--adam-lr",
        str(config["adam_lr"]),
        "--lbfgs-iterations",
        str(config["lbfgs_iterations"]),
        "--lbfgs-history-size",
        str(config["lbfgs_history_size"]),
        "--device",
        str(config.get("device", "cpu")),
        "--seed",
        str(config["seed"]),
        "--w-pde",
        str(config["w_pde"]),
        "--w-ic",
        str(config["w_ic"]),
        "--w-bc",
        str(config["w_bc"]),
        "--w-data",
        str(config["w_data"]),
        "--lr-schedule",
        str(config.get("lr_schedule", "none")),
        "--near-surface-fraction",
        str(config.get("near_surface_fraction", 0.0)),
        "--near-surface-offset-m",
        str(config.get("near_surface_offset_m", 0.003)),
    ]
    return args


def main() -> int:
    name, meta = _winner()
    config = meta.get("training_config") or meta.get("overrides")
    print(f"Winning ablation: {name} (best_total_loss={meta['best_total_loss']})", flush=True)
    _run(_train_args(config))
    _run([PY, "-m", "src.pinn.diagnostics"])
    _run([PY, "-m", "src.pinn.export_surface"])
    _run([PY, "-m", "src.pinn.week2_report"])
    _run([PY, "scripts/run_convergence_study.py"])
    _run([PY, "scripts/snapshot_baseline.py"])
    _run([PY, "scripts/build_week3_comparison.py"])
    _run([PY, "scripts/verify_artifacts.py"])
    _run([PY, "viewer/scripts/build_dashboard.py"])
    _run([PY, "viewer/scripts/check_dashboard.py"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
