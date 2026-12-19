from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_geometry(df, component, stage, save_path):
    data = df[(df["component"] == component) & (df["stage"] == stage)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for profile, group in data.groupby("profile"):
        ax.plot(group["x"], group["rtheta"], label="profile " + str(profile))
    ax.set_title("Stage " + str(stage) + " " + component)
    ax.set_xlabel("x")
    ax.set_ylabel("rtheta")
    ax.grid(alpha=0.3)
    if data["profile"].nunique() <= 10:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_normalized_domain(
    edges_norm,
    save_path,
    polygon_vertices=None,
    title="Normalized 2D Meridional Passage Domain",
):
    """Plot the normalized [0, 1]^2 domain with hub, shroud, inlet, and outlet edges separated."""
    styles = {
        "hub": {"color": "#1f77b4", "linestyle": "-", "linewidth": 2.6, "label": "Hub wall"},
        "shroud": {"color": "#d62728", "linestyle": "-", "linewidth": 2.6, "label": "Shroud wall"},
        "inlet": {"color": "#2ca02c", "linestyle": "--", "linewidth": 2.4, "marker": "o", "markersize": 5, "label": "Inlet"},
        "outlet": {"color": "#9467bd", "linestyle": "-.", "linewidth": 2.4, "marker": "s", "markersize": 5, "label": "Outlet"},
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    if polygon_vertices is not None:
        verts = np.asarray(polygon_vertices)
        ax.fill(verts[:, 0], verts[:, 1], color="#4c78a8", alpha=0.10, label="Fluid domain")

    for edge_name in ("hub", "shroud", "inlet", "outlet"):
        pts = np.asarray(edges_norm[edge_name])
        ax.plot(pts[:, 0], pts[:, 1], **styles[edge_name])
        mid = pts[len(pts) // 2] if len(pts) > 2 else pts.mean(axis=0)
        offsets = {"hub": (0.0, -0.055), "shroud": (0.0, 0.045), "inlet": (0.03, 0.0), "outlet": (-0.03, 0.0)}
        ha = {"hub": "center", "shroud": "center", "inlet": "left", "outlet": "right"}[edge_name]
        dx, dy = offsets[edge_name]
        ax.text(
            mid[0] + dx,
            mid[1] + dy,
            edge_name.capitalize(),
            color=styles[edge_name]["color"],
            fontsize=10,
            fontweight="bold",
            ha=ha,
            va="center",
        )

    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.10, 1.10)
    ax.set_title(title)
    ax.set_xlabel("x_norm [0, 1]")
    ax.set_ylabel("r_norm [0, 1]")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", framealpha=0.92)

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_sampled_domain(
    edges_norm,
    interior_pts,
    boundary_by_edge,
    save_path,
    polygon_vertices=None,
    title="DeepXDE Collocation & Boundary Sampling on Normalized Meridional Passage",
):
    """Overlay sampled interior and boundary points onto the normalized 2D passage."""
    edge_colors = {
        "hub": "#1f77b4",
        "shroud": "#d62728",
        "inlet": "#2ca02c",
        "outlet": "#9467bd",
    }
    edge_markers = {
        "hub": "o",
        "shroud": "^",
        "inlet": "s",
        "outlet": "D",
    }

    fig, ax = plt.subplots(figsize=(9, 5.5))
    if polygon_vertices is not None:
        verts = np.asarray(polygon_vertices)
        ax.fill(verts[:, 0], verts[:, 1], color="#4c78a8", alpha=0.07)

    for edge_name in ("hub", "shroud", "inlet", "outlet"):
        pts = np.asarray(edges_norm[edge_name])
        ax.plot(pts[:, 0], pts[:, 1], color=edge_colors[edge_name], linewidth=1.6, alpha=0.65)

    interior = np.asarray(interior_pts)
    ax.scatter(
        interior[:, 0],
        interior[:, 1],
        s=10,
        color="#334155",
        alpha=0.50,
        edgecolors="none",
        label=f"Interior ({len(interior)})",
        zorder=2,
    )

    for edge_name in ("hub", "shroud", "inlet", "outlet"):
        bpts = np.asarray(boundary_by_edge[edge_name])
        if len(bpts) == 0:
            continue
        ax.scatter(
            bpts[:, 0],
            bpts[:, 1],
            s=18,
            color=edge_colors[edge_name],
            marker=edge_markers[edge_name],
            alpha=0.85,
            edgecolors="white",
            linewidths=0.35,
            label=f"{edge_name.capitalize()} boundary ({len(bpts)})",
            zorder=3,
        )

    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.10, 1.12)
    ax.set_title(title)
    ax.set_xlabel("x_norm [0, 1]")
    ax.set_ylabel("r_norm [0, 1]")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, framealpha=0.92)

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_loss_history(losshistory, save_path, title="PINN Baseline Training Loss History"):
    """Plot total, PDE residual, and BC losses over training iterations."""
    steps = np.asarray(losshistory.steps, dtype=float)
    train_losses = np.asarray(losshistory.loss_train, dtype=float)
    test_losses = np.asarray(losshistory.loss_test, dtype=float)

    pde_train = train_losses[:, :3].sum(axis=1)
    bc_train = train_losses[:, 3:].sum(axis=1)
    total_train = train_losses.sum(axis=1)
    total_test = test_losses.sum(axis=1)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.semilogy(steps, total_train, label="Total train loss", linewidth=2.2, color="#1f77b4")
    ax.semilogy(steps, total_test, label="Total test loss", linewidth=1.8, linestyle="--", color="#ff7f0e")
    ax.semilogy(steps, pde_train, label="PDE residual sum (3 eqs)", linewidth=1.6, color="#2ca02c")
    ax.semilogy(steps, bc_train, label="BC loss sum (5 BCs)", linewidth=1.6, color="#d62728")
    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss (log scale)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(framealpha=0.92)

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_flow_field(domain, model, save_path, nx=140, ny=70):
    """Predict (u_x, u_r, p) over the passage and plot in physical (x, r) coordinates."""
    from matplotlib.path import Path as MplPath

    verts_norm = domain.polygon_vertices(normalized=True)
    poly_path = MplPath(verts_norm)

    xs = np.linspace(0.0, 1.0, nx)
    rs = np.linspace(0.0, 1.0, ny)
    xx_n, rr_n = np.meshgrid(xs, rs)
    grid_norm = np.column_stack([xx_n.ravel(), rr_n.ravel()])
    inside_mask = poly_path.contains_points(grid_norm)

    preds = np.full((grid_norm.shape[0], 3), np.nan, dtype=np.float64)
    if np.any(inside_mask):
        preds[inside_mask] = model.predict(grid_norm[inside_mask].astype(np.float32))

    grid_phys = domain.scaler.to_physical(grid_norm)
    xx_p = grid_phys[:, 0].reshape(ny, nx)
    rr_p = grid_phys[:, 1].reshape(ny, nx)
    verts_phys = domain.polygon_vertices(normalized=False)
    closed_verts = np.vstack([verts_phys, verts_phys[0]])

    titles = ("Dimensionless u_x", "Dimensionless u_r", "Dimensionless p")
    cmaps = ("viridis", "coolwarm", "plasma")
    fig, axes = plt.subplots(3, 1, figsize=(9, 9.5), sharex=True, sharey=True)
    for idx, (ax, field_title, cmap) in enumerate(zip(axes, titles, cmaps)):
        field = preds[:, idx].reshape(ny, nx)
        contour = ax.contourf(xx_p, rr_p, field, levels=32, cmap=cmap)
        ax.plot(closed_verts[:, 0], closed_verts[:, 1], color="black", linewidth=1.1)
        ax.set_title(field_title)
        ax.set_ylabel("r (physical)")
        ax.grid(alpha=0.2)
        fig.colorbar(contour, ax=ax, pad=0.02)

    axes[-1].set_xlabel("x (physical)")
    fig.suptitle("Baseline Meridional PINN Prediction (Physical Coordinates)", y=0.995)

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path
