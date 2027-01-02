"""Build outputs/runs/week3_comparison.md from real run artifacts.

Compares the locked baseline with ablation A/B/C (and the active rerun of the
winning config) using saved train summaries, diagnostics probes, and surface
export summaries.

Run from the repo root after the ablations and the winner rerun:
    python scripts/build_week3_comparison.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "runs" / "week3_comparison.md"


def _load(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _f(value, digits=3):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _e(value, digits=4):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}e}"


def _config_text(config: dict) -> str:
    if not config:
        return "n/a"
    near = float(config.get("near_surface_fraction", 0.0) or 0.0)
    near_text = (
        f"{near:.2f} @ {float(config.get('near_surface_offset_m', 0.0)) * 1000.0:.1f} mm"
        if near > 0
        else "off"
    )
    return (
        f"n_int={config.get('n_interior')}, n_ic={config.get('n_initial')}, "
        f"n_bc={config.get('n_boundary')}, "
        f"w=({config.get('w_pde')}/{config.get('w_ic')}/{config.get('w_bc')}/{config.get('w_data')}), "
        f"resample={config.get('resample_every')}, adam={config.get('adam_steps')} "
        f"@ lr={config.get('adam_lr')}, lbfgs={config.get('lbfgs_iterations')} "
        f"(h={config.get('lbfgs_history_size')}), lr_schedule={config.get('lr_schedule', 'none')}, "
        f"near_surface={near_text}"
    )


def _row(
    name: str,
    summary: dict | None,
    probe: dict | None,
    slice_stats: dict | None,
    surface: dict | None = None,
) -> str:
    if not summary:
        return f"| {name} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"
    p = probe or {}
    s = slice_stats or {}
    best = summary.get("best_total_loss")
    final = (summary.get("final_losses") or {}).get("total")
    wall = summary.get("wall_time_s")
    nan_total = int(p.get("residual_nan_count", 0) or 0) + int(s.get("nonfinite_nan_count", 0) or 0)
    inf_total = int(p.get("residual_inf_count", 0) or 0) + int(s.get("nonfinite_inf_count", 0) or 0)
    return (
        f"| {name} | {_e(best)} | {_e(final)} | {_f(wall, 1)} | "
        f"{_f(p.get('t_min_k'), 1)} / {_f(p.get('t_max_k'), 1)} | "
        f"{_f(p.get('outside_range_percent'), 2)} % | "
        f"{_f(p.get('residual_median_k_per_s'), 2)} / {_f(p.get('residual_p99_k_per_s'), 2)} / {_f(p.get('residual_max_k_per_s'), 2)} | "
        f"{_f(s.get('median_residual_k_per_s'), 2)} / {_f(s.get('max_residual_k_per_s'), 2)} | "
        f"{int(p.get('residual_nan_count', 0) or 0)} / {int(p.get('residual_inf_count', 0) or 0)} | "
        f"{int(s.get('nonfinite_nan_count', 0) or 0)} / {int(s.get('nonfinite_inf_count', 0) or 0)} | "
        f"{nan_total} / {inf_total} |"
    )


def build() -> str:
    baseline_summary = _load(ROOT / "outputs/runs/baseline/train_summary.json")
    baseline_diag = _load(ROOT / "outputs/runs/baseline/diagnostics_summary.json")
    active_summary = _load(ROOT / "outputs/logs/train_summary.json")
    active_diag = _load(ROOT / "outputs/logs/diagnostics_summary.json")
    surface = _load(ROOT / "data/processed/pinn_surface_temperature_summary.json")
    manifest = _load(ROOT / "outputs/runs/baseline/manifest.json")
    gpu = _load(ROOT / "outputs/runs/ablation_d_gpu_benchmark.json")
    convergence = _load(ROOT / "outputs/runs/week3_probe_convergence.json")

    ablations = {}
    for name in ("a", "b", "c"):
        meta = _load(ROOT / f"outputs/runs/ablation_{name}/run_meta.json")
        if meta:
            ablations[name] = meta

    winner = None
    for name, meta in ablations.items():
        best = meta.get("best_total_loss")
        if best is not None and (winner is None or float(best) < float(ablations[winner]["best_total_loss"])):
            winner = name

    header = (
        "| Run | Best total loss | Final total loss | Wall time [s] | "
        "Probe T_hat min / max [K] | Out of [300, 1588.669] K | Probe |r| median / p99 / max [K/s] | "
        "Slice |r| median / max [K/s] | Probe NaN / Inf | Slice NaN / Inf | Total NaN / Inf |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [
        "# AeroTwin Week 3 comparison",
        "",
        f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Constraints kept: physics formulas, SI/Kelvin units, normalization math, "
        "w_data = 0.0, and pinn_temperature_training_ready = false are unchanged. "
        "The locked baseline in outputs/runs/baseline/ is not re-trained or overwritten.",
        "",
        "Run provenance (active rerun of the winning config): "
        f"config = `{active_summary.get('training_config', {}) if active_summary else 'missing'}`; "
        f"git commit in summary = `{active_summary.get('git_commit') if active_summary else 'n/a'}`.",
        "",
        "## Baseline vs Ablation A / B / C vs active run",
        "",
        header,
    ]
    lines.append(
        _row(
            "Baseline (locked)",
            baseline_summary,
            (baseline_diag or {}).get("probe"),
            (baseline_diag or {}).get("residual_slice"),
        )
    )
    for name in ("a", "b", "c"):
        meta = ablations.get(name)
        if not meta:
            lines.append(_row(f"Ablation {name.upper()}", None, None, None))
            continue
        label = f"Ablation {name.upper()}" + (" (winner)" if winner == name else "")
        rows = _row(
            label,
            {
                "best_total_loss": meta.get("best_total_loss"),
                "final_losses": meta.get("final_losses"),
                "wall_time_s": meta.get("wall_time_s"),
            },
            meta.get("probe"),
            meta.get("residual_slice"),
        )
        lines.append(rows)
    active_label = (
        f"Active outputs/ (rerun of Ablation {winner.upper()})"
        if winner
        else "Active outputs/"
    )
    lines.append(
        _row(
            active_label,
            active_summary,
            (active_diag or {}).get("probe"),
            (active_diag or {}).get("residual_slice"),
        )
    )

    lines += [
        "",
        "Probe: 20,000 uniform random points in the axis-aligned geometry box at t = t_final "
        "(seed 0), reporting T_hat min/max, % outside [T_initial, T_gas] = [300, 1588.669] K, "
        "and |r| median/p99/max. Some box points lie outside the solid blade.",
        "",
        "## Configurations",
        "",
        f"- **Baseline (locked)**: {_config_text((baseline_summary or {}).get('training_config', {}))}",
    ]
    for name in ("a", "b", "c"):
        meta = ablations.get(name)
        if meta:
            lines.append(
                f"- **Ablation {name.upper()}**: {_config_text(meta.get('training_config') or meta.get('overrides') or {})}; "
                f"seed = {meta.get('seed')}, device = {meta.get('device')}, "
                f"L-BFGS closures = {meta.get('lbfgs_closure_calls')}"
            )
        else:
            lines.append(f"- **Ablation {name.upper()}**: missing run_meta.json")
    if active_summary:
        lines.append(
            f"- **Active rerun**: {_config_text(active_summary.get('training_config', {}))}; "
            f"wall time = {_f(active_summary.get('wall_time_s'), 1)} s; "
            f"best checkpoint row = {active_summary.get('best_checkpoint_row', {}).get('phase')} "
            f"step {active_summary.get('best_checkpoint_row', {}).get('step')}"
        )

    lines += [
        "",
        "## Non-finite residual handling",
        "",
        "The diagnostics magnitude floor now masks NaN/Inf cells explicitly and counts them "
        "instead of silently clamping them to the floor with np.where. The slice plot title "
        "reports the NaN and Inf cell counts and the gaps stay uncolored. The 20,000-point "
        "probe also counts non-finite |r| values. Counts from this build:",
        "",
    ]
    for label, diag in (
        ("Baseline", baseline_diag),
        ("Active run", active_diag),
    ):
        if not diag:
            lines.append(f"- {label}: diagnostics_summary.json missing")
            continue
        p = diag.get("probe", {})
        s = diag.get("residual_slice", {})
        lines.append(
            f"- {label}: probe NaN={p.get('residual_nan_count')} / Inf={p.get('residual_inf_count')} "
            f"of {p.get('points')} points; slice NaN={s.get('nonfinite_nan_count')} / "
            f"Inf={s.get('nonfinite_inf_count')} of {s.get('total_points')} cells; "
            f"finite below floor={s.get('below_floor_count')}; nonfinite_masked={s.get('nonfinite_masked')}"
        )
    for name in ("a", "b", "c"):
        meta = ablations.get(name)
        if not meta:
            continue
        p = meta.get("probe", {})
        s = meta.get("residual_slice", {})
        lines.append(
            f"- Ablation {name.upper()}: probe NaN={p.get('residual_nan_count')} / Inf={p.get('residual_inf_count')} "
            f"of {p.get('points')} points; slice NaN={s.get('nonfinite_nan_count')} / "
            f"Inf={s.get('nonfinite_inf_count')} of {s.get('total_points')} cells; "
            f"finite below floor={s.get('below_floor_count')}; nonfinite_masked={s.get('nonfinite_masked')}"
        )

    lines += [
        "",
        "## Winning configuration rerun",
        "",
    ]
    if winner:
        lines.append(
            f"Winning config by lowest best weighted total loss: **Ablation {winner.upper()}**. "
            "The active pipeline was re-run with this config: train -> diagnostics -> export_surface -> week2_report."
        )
    else:
        lines.append("No ablation run_meta.json files were found.")
    if surface:
        tk = surface.get("temperature_k", {})
        vm = surface.get("viewer_mesh", {})
        lines += [
            "",
            f"- Exported surface T_hat at t = {surface.get('time_s')} s: min {_f(tk.get('min'), 2)} K, "
            f"max {_f(tk.get('max'), 2)} K, mean {_f(tk.get('mean'), 2)} K over {surface.get('surface_points')} surface points.",
            f"- Viewer mesh: {vm.get('vertices')} vertices, {vm.get('triangles')} triangles, "
            f"{vm.get('time_frames')} frames in [{vm.get('time_start_s')}, {vm.get('time_end_s')}] s; "
            f"data_limited={surface.get('data_limited')}, prediction_validated={surface.get('prediction_validated')}, "
            f"pinn_temperature_training_ready={surface.get('pinn_temperature_training_ready')}.",
            "- Export paths: data/processed/pinn_surface_temperature.csv, "
            "data/processed/pinn_surface_temperature_summary.json, viewer/public/pinn_surface_heatmap.json.",
        ]

    lines += ["", "## Convergence sweep (5k / 20k / 50k probe)", ""]
    if convergence and convergence.get("sweep"):
        lines.append("| Points | Probe T_hat min / max [K] | Out of range [%] | |r| median / p99 / max [K/s] | NaN / Inf |")
        lines.append("| ---: | ---: | ---: | ---: | ---: |")
        for row in convergence["sweep"]:
            lines.append(
                f"| {row.get('points')} | {_f(row.get('t_min_k'), 1)} / {_f(row.get('t_max_k'), 1)} | "
                f"{_f(row.get('outside_range_percent'), 2)} | "
                f"{_f(row.get('residual_median_k_per_s'), 2)} / {_f(row.get('residual_p99_k_per_s'), 2)} / "
                f"{_f(row.get('residual_max_k_per_s'), 2)} | "
                f"{row.get('residual_nan_count')} / {row.get('residual_inf_count')} |"
            )
    else:
        lines.append("Convergence sweep file missing.")

    lines += ["", "## Boundary zone residuals at t_final", ""]
    for label, diag in (("Baseline", baseline_diag), ("Active run", active_diag)):
        zones = (diag or {}).get("boundary_zones")
        if not zones:
            lines.append(f"- {label}: boundary zone stats missing")
            continue
        lines.append(
            f"- {label}: "
            + "; ".join(
                f"{name} median={_f(stats.get('median_k_per_s'), 2)} max={_f(stats.get('max_k_per_s'), 2)} K/s"
                for name, stats in zones.get("zones", {}).items()
            )
        )

    lines += ["", "## Temporal residual profile", ""]
    for label, diag in (("Baseline", baseline_diag), ("Active run", active_diag)):
        temporal = (diag or {}).get("temporal_residual_profile")
        if not temporal:
            lines.append(f"- {label}: temporal profile missing")
            continue
        lines.append(
            f"- {label}: "
            + "; ".join(
                f"t={_f(row.get('time_s'), 2)} s median={_f(row.get('residual_median_k_per_s'), 2)} "
                f"p99={_f(row.get('residual_p99_k_per_s'), 2)} max={_f(row.get('residual_max_k_per_s'), 2)} K/s"
                for row in temporal
            )
        )

    lines += ["", "## Global energy balance", ""]
    for label, summary in (("Baseline", baseline_summary), ("Active run", active_summary)):
        balance = (summary or {}).get("energy_balance")
        if not balance:
            lines.append(f"- {label}: energy balance missing")
            continue
        lines.append(
            f"- {label}: d/dt int rho*cp*T dV = {_e(balance.get('lhs_storage_rate_w'))} W, "
            f"int k*grad(T).n dA = {_e(balance.get('rhs_boundary_flux_w'))} W, "
            f"relative error = {_e(balance.get('relative_error'))} ({balance.get('domain')}, grid {balance.get('grid_per_axis')}^3)"
        )

    lines += ["", "## GPU benchmark (Ablation D, optional)", ""]
    if gpu:
        lines.append(
            f"- Status: {gpu.get('status')} (torch {gpu.get('torch_version')}, cuda_available={gpu.get('cuda_available')})."
        )
    else:
        lines.append("- Not recorded. This PyTorch build is CPU-only (torch.cuda.is_available() = False).")

    lines += [
        "",
        "## Artifact locations and status (Part 1)",
        "",
        "- `outputs/runs/baseline/` holds the locked baseline snapshot: `train_log.csv`, "
        "`train_summary.json`, `final_model.pt`, `train_loss_curve.png`, `diagnostics_summary.json`, `manifest.json`.",
        "- `outputs/logs/train_log.csv` and `outputs/logs/train_summary.json` are written by `src/pinn/train.py`.",
        "- `outputs/checkpoints/final_model.pt` and ignored `outputs/checkpoints/best_model.pt` are written by "
        "`src/pinn/train.py`; `best_model.pt` is the lowest weighted total loss checkpoint and is never tracked in git.",
        "- `data/processed/pinn_surface_temperature.csv`, "
        "`data/processed/pinn_surface_temperature_summary.json`, and "
        "`viewer/public/pinn_surface_heatmap.json` are written by `src/pinn/export_surface.py`.",
        "- `outputs/plots/*` are written by `src/pinn/train.py` and `src/pinn/diagnostics.py`.",
        "- `outputs/logs/diagnostics_summary.json` is written by `src/pinn/diagnostics.py`. It contains the "
        "residual slice statistics and the 20,000-point probe result.",
    ]
    if manifest:
        lines.append(
            "- Manifest: missing artifacts = "
            f"{manifest.get('missing_artifacts') or 'none'}; untracked artifacts = "
            f"{manifest.get('untracked_artifacts') or 'none'}."
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = build()
    OUT.write_text(text, encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT).as_posix()}")
    for line in text.splitlines():
        if line.startswith("| Run ") or line.startswith("| --- ") or line.startswith("| Baseline ") or line.startswith("| Ablation ") or line.startswith("| Active "):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
