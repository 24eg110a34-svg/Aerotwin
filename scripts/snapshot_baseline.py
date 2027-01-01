"""Snapshot the locked baseline artifacts and write an artifact manifest.

Copies the locked baseline logs and final checkpoint into outputs/runs/baseline/
and records where the main training and export artifacts are written, whether
they exist, and whether git tracks them.

Run from the repo root:
    python scripts/snapshot_baseline.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = ROOT / "outputs" / "runs" / "baseline"

COPY_FILES = (
    (Path("outputs/logs/train_log.csv"), "train_log.csv"),
    (Path("outputs/logs/train_summary.json"), "train_summary.json"),
    (Path("outputs/checkpoints/final_model.pt"), "final_model.pt"),
    (Path("outputs/plots/train_loss_curve.png"), "train_loss_curve.png"),
)

ARTIFACT_NOTES = (
    {
        "path": "outputs/logs/train_log.csv",
        "written_by": "src/pinn/train.py",
        "note": "Locked baseline training log. Tracked in git.",
    },
    {
        "path": "outputs/logs/train_summary.json",
        "written_by": "src/pinn/train.py",
        "note": "Locked baseline training summary. Tracked in git.",
    },
    {
        "path": "outputs/checkpoints/final_model.pt",
        "written_by": "src/pinn/train.py",
        "note": "Locked baseline final checkpoint. Tracked in git.",
    },
    {
        "path": "outputs/checkpoints/best_model.pt",
        "written_by": "src/pinn/train.py",
        "note": (
            "Lowest weighted total-loss checkpoint. Ignored by .gitignore; "
            "written on every training run and not tracked."
        ),
    },
    {
        "path": "data/processed/pinn_surface_temperature.csv",
        "written_by": "src/pinn/export_surface.py",
        "note": "Exported surface T_hat at t_final. Tracked in git.",
    },
    {
        "path": "data/processed/pinn_surface_temperature_summary.json",
        "written_by": "src/pinn/export_surface.py",
        "note": "Exported surface T_hat summary. Tracked in git.",
    },
    {
        "path": "viewer/public/pinn_surface_heatmap.json",
        "written_by": "src/pinn/export_surface.py",
        "note": "Viewer heatmap payload. Tracked in git.",
    },
    {
        "path": "outputs/plots/train_loss_curve.png",
        "written_by": "src/pinn/train.py",
        "note": "Training loss curve. Tracked in git.",
    },
    {
        "path": "outputs/plots/pde_residual_slice.png",
        "written_by": "src/pinn/diagnostics.py",
        "note": "PDE residual slice plot. Tracked in git.",
    },
    {
        "path": "outputs/plots/loss_components.png",
        "written_by": "src/pinn/diagnostics.py",
        "note": "Loss component plot. Tracked in git.",
    },
    {
        "path": "outputs/logs/diagnostics_summary.json",
        "written_by": "src/pinn/diagnostics.py",
        "note": "Residual slice statistics and 20,000-point probe summary.",
    },
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_tracked(relative: str) -> bool:
    try:
        result = subprocess.run(
            ["git", "ls-files", "--error-unmatch", relative],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
    except OSError:
        return False
    return result.returncode == 0


def snapshot() -> dict:
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for source_rel, target_name in COPY_FILES:
        source = ROOT / source_rel
        if not source.is_file():
            raise FileNotFoundError(f"Baseline source missing: {source_rel}")
        target = BASELINE_DIR / target_name
        kept = target.is_file()
        if not kept:
            shutil.copy2(source, target)
        copied.append(
            {
                "source": source_rel.as_posix(),
                "copy": target.relative_to(ROOT).as_posix(),
                "bytes": target.stat().st_size,
                "sha256": _sha256(target),
                "kept_existing_snapshot": kept,
            }
        )

    artifacts = []
    for entry in ARTIFACT_NOTES:
        path = ROOT / entry["path"]
        exists = path.is_file()
        artifacts.append(
            {
                "path": entry["path"],
                "written_by": entry["written_by"],
                "exists": exists,
                "bytes": path.stat().st_size if exists else None,
                "git_tracked": _git_tracked(entry["path"]),
                "note": entry["note"],
            }
        )

    manifest = {
        "baseline_snapshot": copied,
        "artifacts": artifacts,
        "missing_artifacts": [item["path"] for item in artifacts if not item["exists"]],
        "untracked_artifacts": [
            item["path"] for item in artifacts if item["exists"] and not item["git_tracked"]
        ],
        "note": (
            "The locked baseline is not re-trained. outputs/runs/baseline holds a "
            "copy of its logs and final checkpoint so later runs cannot lose it. "
            "Existing baseline copies are kept and never overwritten."
        ),
    }
    (BASELINE_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    manifest = snapshot()
    print(f"baseline copies: {len(manifest['baseline_snapshot'])}")
    print("missing artifacts:", manifest["missing_artifacts"] or "none")
    print("untracked artifacts:", manifest["untracked_artifacts"] or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
