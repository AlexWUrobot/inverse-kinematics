"""Workspace map: the arm tries to touch every point of a grid and colors it.

    green  = reachable in a normal (non-singular) pose
    yellow = reachable, but only in a singular pose (arm fully stretched or folded,
             the Jacobian loses rank)
    red    = cannot be reached

Edit the settings below, or override them on the command line:

    python examples/workspace_map.py                          # defaults below
    python examples/workspace_map.py --links 0.6 0.5 0.3      # 3-link arm
    python examples/workspace_map.py --no-gif --show          # just the final map, in a window

Outputs docs/workspace_map.png and docs/workspace.gif.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ik import PlanarArm, damped_least_squares  # noqa: E402

# ------------------------------------------------------------------ settings
LINK_LENGTHS = [0.7, 0.5]      # number of links = len(LINK_LENGTHS), lengths in metres
AREA_SIZE = 2.0                # square side [m]
RESOLUTION = 0.10              # grid spacing [m]  (2 m / 0.1 m -> 21 x 21 points)
BASE = (0.0, 0.0)              # robot base position; the square is centred on (0, 0)
TOUCH_TOL = 0.002              # tip must get within 2 mm to count as touching
SINGULAR_TOL = 0.15            # min singular value of J below this -> (near) singular [m/rad]
RESTARTS = 8                   # extra random initial guesses before giving up
# ---------------------------------------------------------------------------

GREEN, YELLOW, RED = "#2ca02c", "#f2c418", "#d62728"


def solve_point(arm, target, q_warm, rng):
    """Try to touch target. Returns (status, q) with status in {'green','yellow','red'}."""
    guesses = [q_warm] + [rng.uniform(-np.pi, np.pi, arm.n) for _ in range(RESTARTS)]
    best_q, best_err, best_sv = q_warm, np.inf, -1.0
    for q0 in guesses:
        res = damped_least_squares(arm, target, q0, damping=0.05, tol=TOUCH_TOL * 0.5,
                                   max_iter=300)
        err = np.linalg.norm(arm.fk(res.q) - target)
        if err < TOUCH_TOL:
            sv = arm.min_singular_value(res.q)
            if sv > best_sv:
                best_q, best_err, best_sv = res.q, err, sv
            if sv >= SINGULAR_TOL:          # good, non-singular pose found
                return "green", res.q
        elif best_sv < 0 and err < best_err:
            best_q, best_err = res.q, err   # closest best-effort pose so far
    if best_sv >= 0:
        return "yellow", best_q             # reachable, but every pose found is singular
    return "red", best_q


def grid_points():
    n = int(round(AREA_SIZE / RESOLUTION)) + 1
    xs = np.linspace(-AREA_SIZE / 2, AREA_SIZE / 2, n)
    pts = []
    for j, y in enumerate(xs[::-1]):                # top row first
        row = xs if j % 2 == 0 else xs[::-1]        # snake order -> smooth arm motion
        pts += [(x, y) for x in row]
    return np.array(pts)


def main():
    global LINK_LENGTHS, RESOLUTION, AREA_SIZE
    p = argparse.ArgumentParser()
    p.add_argument("--links", type=float, nargs="+", default=LINK_LENGTHS,
                   help="link lengths in metres, e.g. --links 0.7 0.5")
    p.add_argument("--resolution", type=float, default=RESOLUTION)
    p.add_argument("--size", type=float, default=AREA_SIZE)
    p.add_argument("--no-gif", action="store_true", help="skip the animation")
    p.add_argument("--show", action="store_true", help="open a window with the final map")
    args = p.parse_args()
    LINK_LENGTHS, RESOLUTION, AREA_SIZE = args.links, args.resolution, args.size
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    arm = PlanarArm(LINK_LENGTHS)
    base = np.asarray(BASE, float)
    rng = np.random.default_rng(0)
    pts = grid_points()

    q = np.full(arm.n, 0.3)
    results = []
    for pt in pts:
        status, q_sol = solve_point(arm, pt - base, q, rng)
        results.append((pt, status, q_sol))
        if status != "red":
            q = q_sol                                # warm start the next point
    counts = {c: sum(r[1] == c for r in results) for c in ("green", "yellow", "red")}
    print(f"links = {LINK_LENGTHS}  (reach {arm.reach:.2f} m), {len(pts)} points:")
    print(f"  green  (reachable)          {counts['green']}")
    print(f"  yellow (singular pose only) {counts['yellow']}")
    print(f"  red    (unreachable)        {counts['red']}")

    color = {"green": GREEN, "yellow": YELLOW, "red": RED}
    half = AREA_SIZE / 2
    title = f"{arm.n}-link arm, links = {', '.join(f'{l:g}' for l in LINK_LENGTHS)} m"
    legend = [Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
              [(GREEN, f"reachable ({counts['green']})"),
               (YELLOW, f"singular: stretched/folded ({counts['yellow']})"),
               (RED, f"unreachable ({counts['red']})")]]

    def setup(ax, subtitle):
        ax.clear()
        ax.set_xlim(-half - 0.1, half + 0.1)
        ax.set_ylim(-half - 0.1, half + 0.1)
        ax.set_aspect("equal")
        ax.add_patch(plt.Rectangle((-half, -half), AREA_SIZE, AREA_SIZE, fill=False,
                                   ec="#999", ls="--"))
        r_max = arm.reach
        r_min = max(0.0, 2 * max(LINK_LENGTHS) - arm.reach)
        for r in (r_max, r_min):
            if r > 0:
                ax.add_patch(plt.Circle(base, r, fill=False, ec="#bbb", lw=1))
        ax.set_title(f"{title}\n{subtitle}", fontsize=10)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")

    def draw_arm(ax, q_):
        j = arm.joint_positions(q_) + base
        ax.plot(j[:, 0], j[:, 1], "-o", color="#2c7be0", lw=3, ms=5, zorder=5)
        ax.plot(*base, "s", color="k", ms=9, zorder=6)

    def dots(ax, upto):
        for pt, s, _ in results[:upto]:
            ax.plot(*pt, "o", color=color[s], ms=6, zorder=3)

    os.makedirs("docs", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 6.8))
    setup(ax, f"grid {RESOLUTION * 100:g} cm, {len(pts)} points")
    dots(ax, len(results))
    draw_arm(ax, results[-1][2])
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("docs/workspace_map.png", dpi=110)
    print("saved docs/workspace_map.png")

    if not args.no_gif:
        from matplotlib.animation import FuncAnimation, PillowWriter

        def update(i):
            pt, s, q_ = results[i]
            setup(ax, f"point {i + 1}/{len(results)}: ({pt[0]:+.1f}, {pt[1]:+.1f}) → {s}")
            dots(ax, i + 1)
            draw_arm(ax, q_)
            ax.plot(*pt, "o", ms=14, mfc="none", mec="k", zorder=7)
            ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8, frameon=False)

        anim = FuncAnimation(fig, update, frames=len(results))
        anim.save("docs/workspace.gif", writer=PillowWriter(fps=25), dpi=60)
        print("saved docs/workspace.gif")

    if args.show:
        setup(ax, f"grid {RESOLUTION * 100:g} cm, {len(pts)} points")
        dots(ax, len(results))
        ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, fontsize=8, frameon=False)
        plt.show()


if __name__ == "__main__":
    main()
