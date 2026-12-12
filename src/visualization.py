import matplotlib.pyplot as plt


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
