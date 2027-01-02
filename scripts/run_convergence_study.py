from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pinn import diagnostics as diagnostics_module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "outputs" / "checkpoints" / "final_model.pt",
    )
    parser.add_argument("--counts", nargs="+", type=int, default=[5000, 20000, 50000])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "runs" / "week3_probe_convergence.json",
    )
    args = parser.parse_args()
    rows = []
    for count in args.counts:
        probe = diagnostics_module.residual_probe(
            checkpoint_path=args.checkpoint,
            n_points=int(count),
            seed=args.seed,
        )
        rows.append(
            {
                "points": int(probe["points"]),
                "seed": int(probe["seed"]),
                "time_s": probe["time_s"],
                "t_min_k": probe["t_min_k"],
                "t_max_k": probe["t_max_k"],
                "outside_range_percent": probe["outside_range_percent"],
                "residual_median_k_per_s": probe["residual_median_k_per_s"],
                "residual_p99_k_per_s": probe["residual_p99_k_per_s"],
                "residual_max_k_per_s": probe["residual_max_k_per_s"],
                "residual_nan_count": probe["residual_nan_count"],
                "residual_inf_count": probe["residual_inf_count"],
            }
        )
        print(
            f"points={count} median={probe['residual_median_k_per_s']:.3f} "
            f"p99={probe['residual_p99_k_per_s']:.3f} "
            f"max={probe['residual_max_k_per_s']:.3f} "
            f"nan={probe['residual_nan_count']} inf={probe['residual_inf_count']}"
        )
    payload = {
        "checkpoint": args.checkpoint.relative_to(ROOT).as_posix(),
        "seed": args.seed,
        "sweep": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
