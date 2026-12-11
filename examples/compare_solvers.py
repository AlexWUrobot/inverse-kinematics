"""Compare IK solvers on a 4-link planar arm and animate target tracking.

Run from the repo root:
    python examples/compare_solvers.py            # saves docs/solvers.png and docs/demo.gif
    python examples/compare_solvers.py --no-gif
"""

import argparse
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ik import PlanarArm, SOLVERS, damped_least_squares, two_link_ik  # noqa: E402

COLORS = {"Jacobian transpose": "#e08a2c", "Pseudo-inverse": "#d62728",
          "Damped least squares": "#2c7be0", "CCD": "#2ca02c"}


def draw_arm(ax, arm, q, color, lw=3, alpha=1.0, label=None):
    p = arm.joint_positions(q)
    ax.plot(p[:, 0], p[:, 1], "-o", color=color, lw=lw, ms=5, alpha=alpha, label=label)


def compare(arm, target, q0):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    print(f"{'solver':<22}{'iters':>6}{'error':>12}  success")
    for name, solver in SOLVERS.items():
        res = solver(arm, target, q0, tol=1e-4, max_iter=300)
        print(f"{name:<22}{res.iterations:>6}{res.error:>12.2e}  {res.success}")
        errs = [np.linalg.norm(target - arm.fk(q)) for q in res.history]
        a2.semilogy(errs, color=COLORS[name], lw=2, label=f"{name} ({res.iterations} it)")
        draw_arm(a1, arm, res.q, COLORS[name], alpha=0.85, label=name)
    draw_arm(a1, arm, q0, "#999", lw=2, alpha=0.6, label="initial guess")
    a1.plot(*target, "*", ms=18, color="k", label="target")
    a1.add_patch(plt.Circle((0, 0), arm.reach, fill=False, ls="--", color="#bbb"))
    a1.set_aspect("equal")
    a1.set_xlim(-0.5, arm.reach + 0.2)
    a1.set_ylim(-1.0, arm.reach + 0.2)
    a1.set_title("Final poses (4-link arm, redundant → many solutions)")
    a1.legend(fontsize=8, loc="lower right")
    a2.set_xlabel("iteration")
    a2.set_ylabel("tip position error [m]")
    a2.set_title("Convergence")
    a2.grid(alpha=0.3, which="both")
    a2.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("docs/solvers.png", dpi=110)
    print("saved docs/solvers.png")


def animate(arm):
    from matplotlib.animation import FuncAnimation, PillowWriter

    t = np.linspace(0, 2 * np.pi, 90)
    path = np.stack([1.4 + 0.8 * np.sin(t), 1.0 + 0.6 * np.sin(2 * t)], axis=1)
    q = np.array([0.6, 0.4, 0.3, 0.2])
    qs = []
    for p in path:                       # warm start from the previous solution
        q = damped_least_squares(arm, p, q, damping=0.05, tol=1e-4, max_iter=50).q
        qs.append(q.copy())
    l2 = PlanarArm([1.0, 0.8])

    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    def update(i):
        ax.clear()
        ax.plot(path[:, 0], path[:, 1], "--", color="#bbb")
        draw_arm(ax, arm, qs[i], "#2c7be0", label="4-link, damped least squares")
        q2 = two_link_ik(1.0, 0.8, *(path[i] * 0.55), elbow_up=True)
        if q2 is not None:
            draw_arm(ax, l2, q2, "#e08a2c", lw=2.5, label="2-link, analytic (scaled path)")
            ax.plot(*(path[i] * 0.55), "o", color="#e08a2c", ms=7, mfc="none")
        ax.plot(*path[i], "*", ms=16, color="k")
        ax.set_xlim(-0.5, 3.0)
        ax.set_ylim(-0.6, 2.9)
        ax.set_aspect("equal")
        ax.set_title("Inverse kinematics: tip tracks the target")
        ax.legend(loc="upper left", fontsize=8)

    anim = FuncAnimation(fig, update, frames=len(qs))
    anim.save("docs/demo.gif", writer=PillowWriter(fps=20), dpi=70)
    print("saved docs/demo.gif")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-gif", action="store_true")
    args = p.parse_args()
    os.makedirs("docs", exist_ok=True)
    arm = PlanarArm([1.0, 0.8, 0.6, 0.4])
    compare(arm, target=np.array([1.2, 1.6]), q0=np.array([0.1, 0.1, 0.1, 0.1]))
    if not args.no_gif:
        animate(arm)


if __name__ == "__main__":
    main()
