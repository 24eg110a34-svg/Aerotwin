"""Run the deterministic Week 3 ablation training configs.

For each ablation this script:
1. Trains with a fixed seed and the ablation config, writing train_log.csv,
   train_summary.json, final_model.pt, and best_model.pt into
   outputs/runs/ablation_<name>/.
2. Writes the loss curve and diagnostic plots into outputs/plots/ablation_<name>/.
3. Runs the diagnostics probe (20,000 points at t_final) and writes
   diagnostics_summary.json into the run folder.

The module-level output directories of src.pinn.train are pointed at the
ablation folder for the run, so the locked baseline artifacts in outputs/logs/
and outputs/checkpoints/ are not overwritten.

Run from the repo root:
    python scripts/run_week3_ablations.py --only a
    python scripts/run_week3_ablations.py --only a b c
    python scripts/run_week3_ablations.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.pinn import diagnostics as diagnostics_module  # noqa: E402
from src.pinn import train as train_module  # noqa: E402
from src.pinn.physics import HeatPDEConfig  # noqa: E402
from src.pinn.train import TrainingConfig  # noqa: E402

SEED = 42
ABLATION_A = {
    "n_interior": 2048,
    "n_initial": 512,
    "n_boundary": 1024,
    "resample_every": 0,
    "adam_steps": 4000,
    "adam_lr": 5.0e-4,
    "lbfgs_iterations": 300,
    "lbfgs_history_size": 20,
}
ABLATIONS = {
    "a": dict(ABLATION_A),
    "b": {
        **ABLATION_A,
        "w_pde": 5.0,
        "w_ic": 1.0,
        "w_bc": 0.5,
    },
    "c": {
        "n_interior": 4096,
        "n_initial": 1024,
        "n_boundary": 2048,
        "resample_every": 200,
        "adam_steps": 3000,
        "adam_lr": 5.0e-4,
        "lbfgs_iterations": 200,
        "lbfgs_history_size": 20,
        "near_surface_fraction": 0.5,
        "near_surface_offset_m": 0.003,
    },
}


def run_ablation(name: str) -> dict:
    overrides = ABLATIONS[name]
    run_dir = ROOT / "outputs" / "runs" / f"ablation_{name}"
    plot_dir = ROOT / "outputs" / "plots" / f"ablation_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    saved_dirs = (
        train_module.LOG_DIR,
        train_module.CHECKPOINT_DIR,
        train_module.PLOT_DIR,
    )
    train_module.LOG_DIR = run_dir
    train_module.CHECKPOINT_DIR = run_dir
    train_module.PLOT_DIR = plot_dir
    started = time.perf_counter()
    try:
        config = TrainingConfig(seed=SEED, device="cpu", **overrides)
        print(f"=== ablation_{name}: {overrides} ===")
        summary = train_module.train(config, HeatPDEConfig())
        diagnostics = diagnostics_module.generate_diagnostics(
            checkpoint_path=run_dir / "final_model.pt",
            log_csv=run_dir / "train_log.csv",
            out_dir=plot_dir,
            n_probe=20000,
            probe_seed=0,
            summary_json=run_dir / "diagnostics_summary.json",
        )
    finally:
        (
            train_module.LOG_DIR,
            train_module.CHECKPOINT_DIR,
            train_module.PLOT_DIR,
        ) = saved_dirs

    meta = {
        "ablation": name,
        "seed": SEED,
        "device": "cpu",
        "overrides": overrides,
        "training_config": asdict(config),
        "wall_time_s": summary["wall_time_s"],
        "script_wall_time_s": time.perf_counter() - started,
        "best_total_loss": summary["best_total_loss"],
        "best_checkpoint_row": summary["best_checkpoint_row"],
        "final_losses": summary["final_losses"],
        "validation_losses": summary["validation_losses"],
        "adam_steps": summary["adam_steps"],
        "lbfgs_iterations_requested": summary["lbfgs_iterations_requested"],
        "lbfgs_closure_calls": summary["lbfgs_closure_calls"],
        "probe": diagnostics["probe"],
        "residual_slice": diagnostics["residual_slice"],
        "pinn_temperature_training_ready": False,
        "w_data": config.w_data,
        "artifacts": {
            "run_dir": run_dir.relative_to(ROOT).as_posix(),
            "plot_dir": plot_dir.relative_to(ROOT).as_posix(),
            "train_log": (run_dir / "train_log.csv").relative_to(ROOT).as_posix(),
            "train_summary": (run_dir / "train_summary.json").relative_to(ROOT).as_posix(),
            "final_model": (run_dir / "final_model.pt").relative_to(ROOT).as_posix(),
            "diagnostics_summary": (run_dir / "diagnostics_summary.json").relative_to(ROOT).as_posix(),
        },
    }
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"ablation_{name} done: best_total={meta['best_total_loss']:.6e}, "
        f"wall={meta['wall_time_s']:.1f} s"
    )
    return meta


def gpu_benchmark() -> dict:
    """Record the optional GPU benchmark status (ablation D)."""
    result = {
        "ablation": "d",
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
        "note": (
            "GPU benchmark recorded only when a CUDA PyTorch build is installed."
        ),
    }
    if not torch.cuda.is_available():
        result["status"] = "skipped: CUDA is not available in this PyTorch build"
    else:
        device = "cuda"
        config = TrainingConfig(seed=SEED, device=device, **ABLATION_A)
        started = time.perf_counter()
        summary = train_module.train(config, HeatPDEConfig())
        result["status"] = "ran"
        result["wall_time_s"] = summary["wall_time_s"]
        result["per_step_s"] = (
            summary["wall_time_s"] / max(1, summary["adam_steps"])
        )
        result["best_total_loss"] = summary["best_total_loss"]
        result["final_losses"] = summary["final_losses"]
        result["script_wall_time_s"] = time.perf_counter() - started
    out = ROOT / "outputs" / "runs" / "ablation_d_gpu_benchmark.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("gpu benchmark:", result["status"])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Week 3 ablation configs.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(ABLATIONS),
        default=sorted(ABLATIONS),
        help="Ablation names to run (default: all).",
    )
    parser.add_argument(
        "--gpu-benchmark",
        action="store_true",
        help="Also record the optional GPU benchmark (ablation D).",
    )
    args = parser.parse_args()
    for name in args.only:
        run_ablation(name)
    if args.gpu_benchmark:
        gpu_benchmark()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
