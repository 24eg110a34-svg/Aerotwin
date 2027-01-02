from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.pinn.physics import HeatPDEConfig


def _walk_finite(value, path="root"):
    errors = []
    if isinstance(value, dict):
        for key, item in value.items():
            errors.extend(_walk_finite(item, f"{path}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            errors.extend(_walk_finite(item, f"{path}[{index}]"))
    elif isinstance(value, float):
        if not math.isfinite(value):
            errors.append(path)
    return errors


def _tensor_finite(value, path="root"):
    errors = []
    if isinstance(value, dict):
        for key, item in value.items():
            errors.extend(_tensor_finite(item, f"{path}.{key}"))
    elif isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            errors.append(path)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            errors.extend(_tensor_finite(item, f"{path}[{index}]"))
    return errors


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _head_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary", type=Path, default=ROOT / "outputs" / "logs" / "train_summary.json"
    )
    parser.add_argument(
        "--final", type=Path, default=ROOT / "outputs" / "checkpoints" / "final_model.pt"
    )
    parser.add_argument(
        "--best", type=Path, default=ROOT / "outputs" / "checkpoints" / "best_model.pt"
    )
    parser.add_argument(
        "--surface-csv",
        type=Path,
        default=ROOT / "data" / "processed" / "pinn_surface_temperature.csv",
    )
    parser.add_argument(
        "--surface-summary",
        type=Path,
        default=ROOT / "data" / "processed" / "pinn_surface_temperature_summary.json",
    )
    args = parser.parse_args()

    checks = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(("PASS" if ok else "FAIL"), name, detail)

    summary = _load_json(args.summary)
    surface_summary = _load_json(args.surface_summary)
    final_ckpt = torch.load(args.final, map_location="cpu", weights_only=False)
    best_ckpt = torch.load(args.best, map_location="cpu", weights_only=False)

    head = _head_commit()
    check(
        "git_commit_summary",
        summary.get("git_commit") == head,
        f"{summary.get('git_commit')} == {head}",
    )
    check(
        "git_commit_final",
        final_ckpt.get("git_commit") == head,
        f"{final_ckpt.get('git_commit')} == {head}",
    )
    check(
        "git_commit_best",
        best_ckpt.get("git_commit") == head,
        f"{best_ckpt.get('git_commit')} == {head}",
    )
    check(
        "git_commit_surface",
        surface_summary.get("git_commit") == head,
        f"{surface_summary.get('git_commit')} == {head}",
    )

    seed = summary.get("training_config", {}).get("seed")
    check(
        "seed_match",
        seed == final_ckpt.get("seed") == best_ckpt.get("seed") == surface_summary.get("seed"),
        f"seed={seed}",
    )

    t_final = summary.get("pde_config", {}).get("t_final")
    check(
        "t_final_match",
        t_final == final_ckpt.get("t_final") == best_ckpt.get("t_final") == surface_summary.get("time_s"),
        f"t_final={t_final}",
    )

    config = HeatPDEConfig(**summary["pde_config"])
    bounds = config.bounds_si()
    keys = ("x", "y", "z", "t")
    center = [0.5 * (bounds[k][0] + bounds[k][1]) for k in keys]
    half_range = [0.5 * (bounds[k][1] - bounds[k][0]) for k in keys]
    t_scale = max(config.t_gas - config.t_initial, 1.0)
    def _close(a, b):
        return len(a) == len(b) and all(
            math.isclose(float(x), float(y), rel_tol=1e-5, abs_tol=1e-6)
            for x, y in zip(a, b)
        )

    for label, ckpt in (("final", final_ckpt), ("best", best_ckpt)):
        norm = ckpt.get("normalization", {})
        inputs = norm.get("inputs", {})
        output = norm.get("output", {})
        ok = (
            _close(inputs.get("center", []), center)
            and _close(inputs.get("half_range", []), half_range)
            and math.isclose(
                float(output.get("t_ref_k", float("nan"))),
                config.t_initial,
                rel_tol=1e-5,
                abs_tol=1e-6,
            )
            and math.isclose(
                float(output.get("t_scale_k", float("nan"))),
                t_scale,
                rel_tol=1e-5,
                abs_tol=1e-6,
            )
        )
        check(f"scaler_{label}", ok)
    check(
        "scaler_surface",
        surface_summary.get("normalization") == final_ckpt.get("normalization"),
    )

    check(
        "best_step_metadata",
        best_ckpt.get("training", {}).get("step")
        == summary.get("best_checkpoint_row", {}).get("step")
        and best_ckpt.get("training", {}).get("phase")
        == summary.get("best_checkpoint_row", {}).get("phase"),
        f"step={best_ckpt.get('training', {}).get('step')}",
    )

    summary_nonfinite = _walk_finite(summary)
    surface_nonfinite = _walk_finite(surface_summary)
    final_nonfinite = _tensor_finite(final_ckpt) + _walk_finite(
        {k: v for k, v in final_ckpt.items() if k != "model_state_dict"}
    )
    best_nonfinite = _tensor_finite(best_ckpt) + _walk_finite(
        {k: v for k, v in best_ckpt.items() if k != "model_state_dict"}
    )
    check("finite_summary", not summary_nonfinite, str(summary_nonfinite[:3]))
    check("finite_surface_summary", not surface_nonfinite, str(surface_nonfinite[:3]))
    check("finite_final_model", not final_nonfinite, str(final_nonfinite[:3]))
    check("finite_best_model", not best_nonfinite, str(best_nonfinite[:3]))

    csv_errors = []
    row_count = 0
    with args.surface_csv.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row_count, row in enumerate(reader, start=1):
            for column in ("x_m", "y_m", "z_m", "t_s", "T_hat_K"):
                if column in row:
                    try:
                        value = float(row[column])
                    except ValueError:
                        csv_errors.append(f"row {row_count} {column}")
                        continue
                    if not math.isfinite(value):
                        csv_errors.append(f"row {row_count} {column}")
            if "t_s" in row:
                try:
                    if float(row["t_s"]) != t_final:
                        csv_errors.append(f"row {row_count} t_s")
                except ValueError:
                    pass
    check("finite_surface_csv", not csv_errors, str(csv_errors[:3]))
    check(
        "surface_csv_rows",
        row_count == int(surface_summary.get("surface_points", -1)),
        f"{row_count} == {surface_summary.get('surface_points')}",
    )

    failed = [item for item in checks if not item["ok"]]
    print(f"RESULT: {'PASS' if not failed else 'FAIL'}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
