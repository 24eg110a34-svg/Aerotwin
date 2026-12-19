from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde
import numpy as np
import torch

from src.geometry_domain import build_meridional_domain
from src.pinn_model import FlowConfig, build_pinn_data, build_pinn_net, make_navier_stokes_pde
from src.visualization import plot_flow_field, plot_loss_history

LOSS_LABELS = (
    "continuity",
    "x_momentum",
    "r_momentum",
    "inlet_ux",
    "inlet_ur",
    "wall_ux",
    "wall_ur",
    "outlet_p",
)


class StepTimerCallback(dde.callbacks.Callback):
    """Logs wall-clock elapsed time and average seconds per 1,000 iterations."""

    def __init__(self, interval: int = 1000) -> None:
        super().__init__()
        self.interval = interval
        self.t_start = 0.0
        self.t_last = 0.0
        self.step_last = 0
        self.records: list[dict] = []

    def on_train_begin(self) -> None:
        self.t_start = time.perf_counter()
        self.t_last = self.t_start
        self.step_last = int(self.model.train_state.step)

    def on_epoch_end(self) -> None:
        step = int(self.model.train_state.step)
        if step > self.step_last and (step - self.step_last) >= self.interval:
            now = time.perf_counter()
            chunk_s = now - self.t_last
            delta_steps = step - self.step_last
            per_1k = chunk_s * (1000.0 / delta_steps)
            self.records.append(
                {
                    "step": step,
                    "chunk_seconds": chunk_s,
                    "seconds_per_1k": per_1k,
                    "elapsed_seconds": now - self.t_start,
                }
            )
            print(
                f"[timing] step={step} | chunk={chunk_s:.2f}s | {per_1k:.2f}s/1k steps | total={now - self.t_start:.2f}s",
                flush=True,
            )
            self.t_last = now
            self.step_last = step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline 2D meridional Navier-Stokes PINN.")
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--reynolds", type=float, default=100.0)
    parser.add_argument("--hidden-layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=50)
    parser.add_argument("--num-domain", type=int, default=200)
    parser.add_argument("--num-boundary", type=int, default=100)
    parser.add_argument("--num-test", type=int, default=80)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--checkpoint-period", type=int, default=1000)
    parser.add_argument("--display-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--axisymmetric", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baseline_pinn"))
    return parser.parse_args()


def _count_bc_points(boundary_pts: np.ndarray, predicates: dict[str, object]) -> dict[str, int]:
    counts = {name: sum(1 for pt in boundary_pts if pred(pt, True)) for name, pred in predicates.items()}
    for name, count in counts.items():
        if count == 0:
            raise AssertionError(f"Boundary predicate '{name}' matched 0 sampled boundary points.")
    return counts


def _check_finite_losses(losshistory) -> None:
    for split_name, values in (("loss_train", losshistory.loss_train), ("loss_test", losshistory.loss_test)):
        arr = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise AssertionError(f"Detected NaN or Inf in {split_name}!")


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() and args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dde.config.set_random_seed(args.seed)

    out_dir = args.output_dir
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    domain = build_meridional_domain(bounds_out=Path("data/processed/meridional_domain_bounds.json"))
    config = FlowConfig.from_scaler(domain.scaler, reynolds=args.reynolds, axisymmetric=args.axisymmetric)
    pde_fn = make_navier_stokes_pde(config)
    geom, predicates, bcs, data = build_pinn_data(
        domain,
        pde_fn,
        num_domain=args.num_domain,
        num_boundary=args.num_boundary,
        num_test=args.num_test,
    )

    bc_x = data.train_x_bc
    bc_counts = _count_bc_points(bc_x, predicates)
    net = build_pinn_net(hidden_layers=args.hidden_layers, width=args.width)
    model = dde.Model(data, net)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Training PINN | backend={dde.backend.backend_name} | device={device} | threads={torch.get_num_threads()} | "
        f"layers={[2] + [args.width] * args.hidden_layers + [3]} | Re={args.reynolds} | "
        f"domain={args.num_domain} | boundary={args.num_boundary} | test={args.num_test}",
        flush=True,
    )
    print(f"BC anchor counts: {bc_counts}", flush=True)

    t_compile = time.perf_counter()
    model.compile("adam", lr=args.lr)
    compile_s = time.perf_counter() - t_compile

    ckpt_callback = dde.callbacks.ModelCheckpoint(
        str(ckpt_dir / "pinn_ckpt"),
        save_better_only=False,
        period=args.checkpoint_period,
    )
    timer_callback = StepTimerCallback(interval=args.display_every)

    t_train = time.perf_counter()
    losshistory, train_state = model.train(
        iterations=args.iterations,
        display_every=args.display_every,
        callbacks=[ckpt_callback, timer_callback],
    )
    train_s = time.perf_counter() - t_train

    _check_finite_losses(losshistory)

    final_model_prefix = str(ckpt_dir / "pinn_final")
    saved_final_path = model.save(final_model_prefix)
    dde.saveplot(losshistory, train_state, issave=True, isplot=False, output_dir=str(out_dir))

    loss_plot = plot_loss_history(losshistory, out_dir / "loss_history.png")
    flow_plot = plot_flow_field(domain, model, out_dir / "flow_field.png")

    ckpt_files = sorted(str(p) for p in ckpt_dir.glob("*") if p.is_file())
    best_total_train = float(np.sum(train_state.best_loss_train))
    best_total_test = float(np.sum(train_state.best_loss_test))
    final_train = [float(v) for v in losshistory.loss_train[-1]]
    final_test = [float(v) for v in losshistory.loss_test[-1]]

    summary = {
        "backend": dde.backend.backend_name,
        "device": device,
        "architecture": {
            "layer_sizes": [2] + [args.width] * args.hidden_layers + [3],
            "activation": "tanh",
            "initializer": "Glorot normal",
        },
        "training": {
            "optimizer": "adam",
            "learning_rate": args.lr,
            "iterations": args.iterations,
            "reynolds": args.reynolds,
            "axisymmetric": args.axisymmetric,
            "num_domain": args.num_domain,
            "num_boundary": args.num_boundary,
            "num_test": args.num_test,
            "bc_anchor_counts": bc_counts,
            "seed": args.seed,
        },
        "timing": {
            "compile_seconds": compile_s,
            "train_seconds": train_s,
            "seconds_per_1k_steps": train_s * (1000.0 / args.iterations),
            "interval_records": timer_callback.records,
        },
        "loss_labels": list(LOSS_LABELS),
        "nan_detected": False,
        "initial_loss_train": [float(v) for v in losshistory.loss_train[0]],
        "final_loss_train": final_train,
        "final_total_train": float(sum(final_train)),
        "final_loss_test": final_test,
        "final_total_test": float(sum(final_test)),
        "best_step": int(train_state.best_step),
        "best_total_train": best_total_train,
        "best_total_test": best_total_test,
        "outputs": {
            "loss_dat": str(out_dir / "loss.dat"),
            "train_dat": str(out_dir / "train.dat"),
            "test_dat": str(out_dir / "test.dat"),
            "loss_plot": str(loss_plot),
            "flow_plot": str(flow_plot),
            "final_checkpoint": str(saved_final_path),
            "checkpoint_files": ckpt_files,
        },
    }

    summary_path = out_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved summary: {summary_path}")
    print(f"Saved DeepXDE logs: loss.dat, train.dat, test.dat in {out_dir}")
    print(f"Saved plots: {loss_plot}, {flow_plot}")
    print(f"Saved checkpoints ({len(ckpt_files)} files): {ckpt_dir}")
    print(
        f"Runtime: compile={compile_s:.2f}s | train={train_s:.2f}s | "
        f"avg={summary['timing']['seconds_per_1k_steps']:.2f}s per 1,000 steps"
    )
    print(
        f"Loss: initial={sum(summary['initial_loss_train']):.3e} -> "
        f"final={summary['final_total_train']:.3e} | "
        f"best={summary['best_total_train']:.3e} (step {summary['best_step']})"
    )


if __name__ == "__main__":
    main()
