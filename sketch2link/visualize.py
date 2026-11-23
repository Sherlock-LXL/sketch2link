"""无界面绘图与 GIF 动画导出。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
from pathlib import Path
from .kinematics import forward, validate


def mechanism_animation(parameters, output, branch=1, frames=96):
    validity = validate(parameters, branch)
    if not validity.valid:
        raise ValueError(validity.reason)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    state = forward(parameters, np.arange(frames) * 2 * np.pi / frames, branch)
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    allpoints = np.r_[state["B"], state["C"], state["P"], [[0, 0], [1, 0]]]
    lo, hi = allpoints.min(axis=0) - 0.2, allpoints.max(axis=0) + 0.2
    ax.set(
        xlim=(lo[0], hi[0]),
        ylim=(lo[1], hi[1]),
        aspect="equal",
        title="Sketch2Link | fixed branch, full input revolution",
        xlabel="x / ground length",
        ylabel="y / ground length",
    )
    ax.plot(*state["P"].T, color=".8", lw=1)
    (links,) = ax.plot([], [], "o-", lw=3, color="#2563eb")
    (penarm,) = ax.plot([], [], "o--", lw=1.5, color="#e87921")
    (trail,) = ax.plot([], [], color="#e87921", lw=2)
    ax.plot([0, 1], [0, 0], "ks-", lw=3)
    ax.text(0, -0.12, "A")
    ax.text(1, -0.12, "D")

    def update(i):
        B, C, P = state["B"][i], state["C"][i], state["P"][i]
        chain = np.array([[0, 0], B, C, [1, 0]])
        links.set_data(*chain.T)
        penarm.set_data(*np.array([B, P, C]).T)
        trail.set_data(*state["P"][: i + 1].T)
        return links, penarm, trail

    FuncAnimation(fig, update, frames=frames, interval=50).save(output, writer=PillowWriter(fps=20))
    plt.close(fig)


def comparison_panel(targets, predictions, parameters, errors, output, titles=None):
    from .metrics import align_curves

    rows = len(targets)
    fig, axs = plt.subplots(
        rows, 2, figsize=(10, 3.3 * rows), squeeze=False, constrained_layout=True
    )
    for i, (target, prediction, p, error) in enumerate(
        zip(targets, predictions, parameters, errors)
    ):
        aligned, _, _ = align_curves(prediction, target)
        ax = axs[i, 0]
        ax.plot(*np.r_[target, target[:1]].T, lw=2, label="Target")
        ax.plot(*np.r_[aligned, aligned[:1]].T, "--", lw=2, label="Simulation")
        ax.set(
            aspect="equal",
            title=(titles[i] if titles else f"Test {i + 1}") + f" | RMS error {error:.4f}",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
        state = forward(p, [0])
        B, C, P = state["B"][0], state["C"][0], state["P"][0]
        chain = np.array([[0, 0], B, C, [1, 0]])
        ax = axs[i, 1]
        ax.plot(*chain.T, "o-", lw=3)
        ax.plot([0, 1], [0, 0], "ks-", lw=3)
        ax.plot(*np.array([B, P, C]).T, "o--", color="#e87921")
        for label, pos in zip(["A", "B", "C", "D", "P"], [[0, 0], B, C, [1, 0], P]):
            ax.annotate(label, pos, xytext=(4, 4), textcoords="offset points")
        ax.set(aspect="equal", title="a,b,c,u,v = " + ", ".join(f"{x:.3f}" for x in p))
        ax.grid(alpha=0.2)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
