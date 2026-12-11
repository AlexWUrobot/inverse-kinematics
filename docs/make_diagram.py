"""Generate docs/ik_diagram.svg: how inverse kinematics works.

    python docs/make_diagram.py
"""

import os
import sys
from html import escape

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ik import PlanarArm, two_link_ik  # noqa: E402

W, H = 1200, 1870
FONT = "Helvetica, Arial, sans-serif"
INK, MUTED, LINE, PANEL = "#1f2328", "#57606a", "#d0d7de", "#f6f8fa"
BLUE, ORANGE, GREEN, RED, PURPLE = "#2c7be0", "#e08a2c", "#2ca02c", "#d62728", "#8250df"
out = []


def text(x, y, s, size=14, weight="normal", fill=INK, anchor="start", italic=False):
    st = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
               f'fill="{fill}" text-anchor="{anchor}"{st}>{escape(s)}</text>')


def lines(x, y, rows, size=13.5, gap=20, **kw):
    for i, r in enumerate(rows):
        text(x, y + i * gap, r, size=size, **kw)


def rect(x, y, w, h, fill="#fff", stroke=LINE, r=10, sw=1.5, dash=False):
    d = ' stroke-dasharray="6 5"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def line(x1, y1, x2, y2, color=MUTED, w=2.2, arrow=False, dash=False, opacity=1.0):
    m = ' marker-end="url(#ah)"' if arrow else ""
    d = ' stroke-dasharray="6 5"' if dash else ""
    out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
               f'stroke-width="{w}" stroke-opacity="{opacity}" stroke-linecap="round"{m}{d}/>')


def circle(x, y, r, fill="none", stroke="none", w=1.5, dash=False, opacity=1.0):
    d = ' stroke-dasharray="5 5"' if dash else ""
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" '
               f'stroke-width="{w}" opacity="{opacity}"{d}/>')


def arc(cx, cy, r, a0, a1, color, w=2):
    """Arc from angle a0 to a1 (radians, math convention, y up)."""
    x0, y0 = cx + r * np.cos(a0), cy - r * np.sin(a0)
    x1, y1 = cx + r * np.cos(a1), cy - r * np.sin(a1)
    large = 1 if abs(a1 - a0) > np.pi else 0
    sweep = 0 if a1 > a0 else 1
    out.append(f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 {large} {sweep} {x1:.1f},{y1:.1f}" '
               f'fill="none" stroke="{color}" stroke-width="{w}"/>')


def draw_arm(pts, color, w=7, opacity=1.0, joints=True):
    for a, b in zip(pts[:-1], pts[1:]):
        line(*a, *b, color=color, w=w, opacity=opacity)
    if joints:
        for p in pts[:-1]:
            circle(*p, 6.5, fill="#fff", stroke=color, w=2.5, opacity=opacity)
        circle(*pts[-1], 5, fill=color, opacity=opacity)


def section(y, s):
    text(40, y, s, 21, "bold", fill=BLUE)


# ------------------------------------------------------------------ header
out.append(f'<rect width="{W}" height="{H}" fill="#fff"/>')
text(40, 52, "Inverse Kinematics (IK) — how a robot arm finds its joint angles", 30, "bold")
text(40, 80, "Forward kinematics asks “where is the hand?”. Inverse kinematics asks "
             "“how do I bend the joints to put the hand there?”", 16, fill=MUTED)

# ------------------------------------------------------------------ 1. FK vs IK
section(130, "1 · Forward vs. inverse kinematics")
bx, by, bw, bh = 40, 150, 330, 150
rect(bx, by, bw, bh, fill=PANEL)
text(bx + 20, by + 34, "Joint space  q", 18, "bold")
lines(bx + 20, by + 64, ["q = (θ₁, θ₂, …, θₙ)", "what the motors control",
                         "e.g. encoder angles"], size=14.5, gap=23)
rect(830, by, bw, bh, fill=PANEL)
text(850, by + 34, "Task space  x", 18, "bold")
lines(850, by + 64, ["x = (x, y, z, orientation)", "where the hand / tool is",
                     "what the task specifies"], size=14.5, gap=23)
line(bx + bw + 8, by + 48, 822, by + 48, color=GREEN, w=3, arrow=True)
text(600, by + 36, "Forward kinematics:  x = f(q)", 16, "bold", GREEN, "middle")
line(822, by + 108, bx + bw + 8, by + 108, color=RED, w=3, arrow=True)
text(600, by + 96, "Inverse kinematics:  q = f⁻¹(x*)", 16, "bold", RED, "middle")
text(600, by + 136, "hard: nonlinear (sin/cos), may have 0, 1, 2 … ∞ solutions", 13, fill=MUTED, anchor="middle",
     italic=True)
text(600, by + 72, "easy & unique → chain the link transforms", 13,
     fill=MUTED, anchor="middle", italic=True)

# ------------------------------------------------------------------ 2. analytic 2-link
sy = 355
section(sy, "2 · Analytic (closed-form) IK for a 2-link arm")
px, py, pw, ph = 40, sy + 18, 560, 380
rect(px, py, pw, ph, fill="#fbfcfd")
l1, l2 = 1.0, 0.75
tx, ty = 1.05, 1.0
S = 118
ox, oy = px + 110, py + ph - 60


def P(p):
    return ox + p[0] * S, oy - p[1] * S


arm2 = PlanarArm([l1, l2])
out.append(f'<clipPath id="c2"><rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10"/></clipPath><g clip-path="url(#c2)">')
# reachable workspace annulus
circle(ox, oy, (l1 + l2) * S, stroke="#c8d1da", dash=True)
circle(ox, oy, (l1 - l2) * S, stroke="#c8d1da", dash=True)
text(ox + (l1 + l2) * S * np.cos(0.25) + 6, oy - (l1 + l2) * S * np.sin(0.25),
     "max reach l₁+l₂", 12, fill=MUTED)
out.append("</g>")
# base
out.append(f'<rect x="{ox-22}" y="{oy+6}" width="44" height="12" fill="{MUTED}"/>')
q_up = two_link_ik(l1, l2, tx, ty, elbow_up=True)
q_dn = two_link_ik(l1, l2, tx, ty, elbow_up=False)
pts_dn = [P(p) for p in arm2.joint_positions(q_dn)]
pts_up = [P(p) for p in arm2.joint_positions(q_up)]
draw_arm(pts_dn, ORANGE, w=6, opacity=0.55)
draw_arm(pts_up, BLUE, w=7)
# r line and angles
line(*P((0, 0)), *P((tx, ty)), color=MUTED, w=1.5, dash=True)
line(*P((0, 0)), *P((0.55, 0)), color=MUTED, w=1.5)
arc(ox, oy, 45, 0, q_up[0], BLUE, 2.5)
text(ox + 52, oy - 8, "θ₁", 16, "bold", BLUE)
# theta2 arc at elbow (relative to link-1 extension)
e = arm2.joint_positions(q_up)[1]
ex, ey = P(e)
line(ex, ey, ex + 0.35 * S * np.cos(q_up[0]), ey - 0.35 * S * np.sin(q_up[0]),
     color=MUTED, w=1.5, dash=True)
arc(ex, ey, 34, q_up[0] + q_up[1], q_up[0], BLUE, 2.5)
text(ex + 30, ey - 26, "θ₂", 16, "bold", BLUE)
text((ox + ex) / 2 - 24, (oy + ey) / 2 + 2, "l₁", 16, "bold")
text((ex + P((tx, ty))[0]) / 2 + 6, (ey + P((tx, ty))[1]) / 2 + 18, "l₂", 16, "bold")
gx, gy = P((tx, ty))
circle(gx, gy, 13, stroke=RED, w=2.5)
line(gx - 18, gy, gx + 18, gy, RED, 2)
line(gx, gy - 18, gx, gy + 18, RED, 2)
text(gx + 20, gy - 14, "target (x, y)", 14, "bold", RED)
text(P((0.45, 0.62))[0] + 30, P((0.45, 0.62))[1] + 34, "r", 15, "bold", MUTED, italic=True)
# legend
lx, ly = px + 18, py + 28
line(lx, ly - 5, lx + 30, ly - 5, BLUE, 6)
text(lx + 40, ly, "elbow-up solution", 13.5)
line(lx, ly + 19, lx + 30, ly + 19, ORANGE, 6, opacity=0.55)
text(lx + 40, ly + 24, "elbow-down solution (also valid!)", 13.5)

fx, fy, fw = 625, sy + 18, 535
rect(fx, fy, fw, ph, fill=PANEL)
text(fx + 20, fy + 34, "Geometry → formulas", 17, "bold")
steps = [
    ("① Distance to target", "r² = x² + y²"),
    ("② Law of cosines gives the elbow", "cos θ₂ = (r² − l₁² − l₂²) / (2 l₁ l₂)"),
    ("③ Two signs → two solutions", "θ₂ = atan2(±√(1 − cos²θ₂), cos θ₂)"),
    ("④ Shoulder = target angle − offset", "θ₁ = atan2(y, x) − atan2(l₂ sin θ₂, l₁ + l₂ cos θ₂)"),
]
for i, (h, f) in enumerate(steps):
    yy = fy + 70 + i * 56
    text(fx + 20, yy, h, 14.5, "bold", BLUE)
    text(fx + 20, yy + 23, f, 14.5, fill=INK)
text(fx + 20, fy + 305, "|cos θ₂| > 1  →  target is outside the reachable ring:", 13.5, fill=RED)
text(fx + 20, fy + 325, "no solution exists.", 13.5, fill=RED)
text(fx + 20, fy + 355, "Exact and instant, but only exists for simple geometries", 13.5,
     fill=MUTED, italic=True)
text(fx + 20, fy + 373, "(e.g. 6-DOF arms with a spherical wrist).", 13.5, fill=MUTED, italic=True)

# ------------------------------------------------------------------ 3. numerical loop
sy3 = sy + ph + 75
section(sy3, "3 · Numerical IK: iterate with the Jacobian (works for any arm)")
boxes = [
    ("① Initial guess", ["q₀ = current pose", "(warm start)"]),
    ("② Forward kinematics", ["x = f(q)", "where is the hand now?"]),
    ("③ Error", ["e = x* − f(q)", "|e| < tol ?  → done ✓"]),
    ("④ Jacobian", ["J = ∂f/∂q", "how each joint moves x"]),
    ("⑤ Step & update", ["Δq = J⁺ e   (see table)", "q ← q + Δq"]),
]
bw3, bh3, gap3 = 204, 104, 25
by3 = sy3 + 22
for i, (h, body) in enumerate(boxes):
    x0 = 40 + i * (bw3 + gap3)
    rect(x0, by3, bw3, bh3, fill=PANEL, stroke=GREEN if i == 2 else LINE)
    text(x0 + 14, by3 + 30, h, 15.5, "bold")
    lines(x0 + 14, by3 + 58, body, size=14, gap=22)
    if i < 4:
        line(x0 + bw3 + 2, by3 + bh3 / 2, x0 + bw3 + gap3 - 4, by3 + bh3 / 2, arrow=True)
# loop back arrow from box 5 to box 2
x5 = 40 + 4 * (bw3 + gap3) + bw3 / 2
x2 = 40 + 1 * (bw3 + gap3) + bw3 / 2
yl = by3 + bh3 + 28
out.append(f'<path d="M{x5},{by3 + bh3 + 2} L{x5},{yl} L{x2},{yl} L{x2},{by3 + bh3 + 6}" '
           f'fill="none" stroke="{BLUE}" stroke-width="2.2" stroke-dasharray="6 5" '
           f'marker-end="url(#ah)"/>')
text((x5 + x2) / 2, yl + 20, "repeat until the error is small (typically 5–50 iterations)", 13.5,
     fill=BLUE, anchor="middle", italic=True)

# Jacobian intuition panel + small figure
jy = yl + 45
rect(40, jy, 1120, 250, fill="#fbfcfd")
text(60, jy + 32, "What the Jacobian means", 17, "bold")
lines(60, jy + 62, [
    "J maps small joint motions to small hand motions:  Δx ≈ J(q) Δq.",
    "For a revolute joint i, column i of J is  ẑ × (p_tip − p_i):",
    "turning joint i swings the tip perpendicular to the line joint→tip,",
    "faster the farther away the tip is.",
    "IK inverts this local, linear map:  Δq ≈ J⁻¹ Δx, and repeats",
    "because the map changes as the arm moves.",
], size=14.5, gap=24)
text(60, jy + 222, "Redundant arm (n joints > task dims): J is wide → infinitely many Δq;",
     13.5, fill=PURPLE)
text(60, jy + 240, "J⁺ picks the smallest one, and the null space can serve secondary goals.",
     13.5, fill=PURPLE)
# small 3-link figure showing jacobian columns
arm3 = PlanarArm([1.0, 0.8, 0.6])
q3 = np.array([0.35, 0.7, 0.6])
S3, ox3, oy3 = 85, 800, jy + 212
pts = arm3.joint_positions(q3)
pp = [(ox3 + p[0] * S3, oy3 - p[1] * S3) for p in pts]
draw_arm(pp, MUTED, w=6)
Jc = arm3.jacobian(q3)
cols = [RED, ORANGE, GREEN]
for i in range(3):
    line(*pp[i], *pp[-1], color=cols[i], w=1.3, dash=True, opacity=0.8)
    v = Jc[:, i] * 0.38 * S3
    line(*pp[-1], pp[-1][0] + v[0], pp[-1][1] - v[1], color=cols[i], w=3, arrow=True)
    text(pp[-1][0] + v[0] + (6 if v[0] >= 0 else -60), pp[-1][1] - v[1] - 4,
         f"col {i + 1}", 13, "bold", cols[i])
text(ox3 - 10, oy3 + 26, "tip velocity from each joint = columns of J", 12.5, fill=MUTED,
     italic=True)

# ------------------------------------------------------------------ 4. challenges
sy4 = jy + 250 + 55
section(sy4, "4 · Why IK is tricky")
cards = [
    ("No solution", RED, ["Target outside the workspace", "(too far / too close).",
                          "Best effort: get as close as", "possible (damped LS does)."]),
    ("Multiple solutions", ORANGE, ["Elbow up / down, wrist flip.", "6-DOF arm: up to 8–16.",
                                    "Choose: closest to current q,", "within joint limits."]),
    ("Infinite solutions", PURPLE, ["Redundant arms (7-DOF, snakes).", "Use extra freedom for",
                                    "obstacle / limit avoidance", "via null-space motion."]),
    ("Singularities", BLUE, ["Arm fully stretched / folded:", "J loses rank, J⁻¹ → ∞,",
                             "joints spin wildly.", "Fix: damping λ in J⁺."]),
]
cw, chh = 265, 150
for i, (h, c, body) in enumerate(cards):
    x0 = 40 + i * (cw + 20)
    rect(x0, sy4 + 18, cw, chh, fill="#fff", stroke=c, sw=2)
    text(x0 + 16, sy4 + 46, h, 16, "bold", c)
    lines(x0 + 16, sy4 + 72, body, size=13.5, gap=20)

# ------------------------------------------------------------------ 5. methods table
sy5 = sy4 + 18 + chh + 55
section(sy5, "5 · Choosing an IK method")
cols5 = [("Method", 190), ("Update rule", 300), ("Speed / convergence", 200),
         ("Near singularities", 190), ("Best for", 240)]
rows5 = [
    ("Analytic", "closed-form geometry (sec. 2)", "instant, exact, all solutions",
     "explicitly handled", "2–3 link, 6-DOF spherical wrist"),
    ("Jacobian transpose", "Δq = α Jᵀ e", "cheap per step, slow (23 it*)",
     "stable", "simple / embedded"),
    ("Pseudo-inverse", "Δq = J⁺ e", "fast, quadratic (7 it*)", "unstable — blows up",
     "well-conditioned poses"),
    ("Damped least squares", "Δq = Jᵀ(JJᵀ + λ²I)⁻¹ e", "fast (7 it*)", "robust ✓",
     "general default for robots"),
    ("CCD", "rotate one joint at a time", "simple, medium (14 it*)", "stable",
     "animation, games, chains"),
    ("Optimization (SQP, …)", "min ‖e‖² s.t. limits, collisions", "slower per solve",
     "robust", "constraints & extra objectives"),
]
tx0, ty0, rh, hh = 40, sy5 + 20, 38, 38
tw = sum(c[1] for c in cols5)
rect(tx0, ty0, tw, hh + rh * len(rows5), r=8)
out.append(f'<rect x="{tx0}" y="{ty0}" width="{tw}" height="{hh}" rx="8" fill="#eaeef2"/>')
out.append(f'<rect x="{tx0}" y="{ty0 + hh + rh * 3}" width="{tw}" height="{rh}" fill="#e7f0fc" '
           f'stroke="{BLUE}" stroke-width="2"/>')
cx = tx0
for n, w in cols5:
    text(cx + 12, ty0 + 25, n, 14, "bold")
    cx += w
for i, row in enumerate(rows5):
    ry = ty0 + hh + i * rh
    if i:
        line(tx0, ry, tx0 + tw, ry, LINE, 1)
    cx = tx0
    for j, (cell, (_, w)) in enumerate(zip(row, cols5)):
        text(cx + 12, ry + 25, cell, 14 if j == 0 else 13.5, "bold" if j == 0 else "normal",
             BLUE if i == 3 and j == 0 else INK)
        cx += w
text(40, ty0 + hh + rh * len(rows5) + 24,
     "* iterations to 1e-4 m on the 4-link example in examples/compare_solvers.py", 12.5,
     fill=MUTED, italic=True)

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="{FONT}"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" '
       f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
       f'<path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>'
       + "\n".join(out) + "</svg>")
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ik_diagram.svg")
with open(dst, "w", encoding="utf-8") as fh:
    fh.write(svg)
print("wrote", dst)
