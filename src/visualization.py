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
