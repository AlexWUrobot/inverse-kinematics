# Inverse Kinematics

A small, readable NumPy implementation of **inverse kinematics (IK)** for robot arms, with an explanatory diagram, analytic and numerical solvers, and a demo comparing them.

![IK demo](docs/demo.gif)

## How inverse kinematics works

![IK diagram](docs/ik_diagram.svg)

- **Forward kinematics (FK)** maps joint angles to the hand pose, $x = f(q)$. It is easy: chain the link transforms, and there is one answer.
- **Inverse kinematics (IK)** goes the other way: given a target pose $x^*$, find joint angles $q$ with $f(q) = x^*$. It is hard because $f$ is nonlinear, and there may be no solution, several, or infinitely many.

### 1. Analytic IK (2-link arm)

With link lengths $l_1, l_2$ and target $(x, y)$:

$$\cos\theta_2 = \frac{x^2 + y^2 - l_1^2 - l_2^2}{2 l_1 l_2}, \qquad
\theta_2 = \operatorname{atan2}\!\left(\pm\sqrt{1-\cos^2\theta_2},\ \cos\theta_2\right)$$

$$\theta_1 = \operatorname{atan2}(y, x) - \operatorname{atan2}(l_2 \sin\theta_2,\ l_1 + l_2\cos\theta_2)$$

The $\pm$ gives the elbow-up and elbow-down solutions. If $|\cos\theta_2| > 1$, the target is out of reach.

### 2. Numerical IK (any arm)

```mermaid
flowchart LR
    A["① Initial guess q"] --> B["② FK: x = f(q)"]
    B --> C{"③ e = x* − f(q)<br/>|e| < tol?"}
    C -- yes --> D["done ✓"]
    C -- no --> E["④ Jacobian J(q)"]
    E --> F["⑤ Δq = J⁺ e<br/>q ← q + Δq"]
    F --> B
```

The Jacobian $J = \partial f / \partial q$ tells how each joint moves the hand: $\Delta x \approx J\,\Delta q$. IK inverts this local linear map and repeats, because $J$ changes as the arm moves. For a revolute joint $i$, column $i$ of $J$ is $\hat z \times (p_\text{tip} - p_i)$.

| Method | Update rule | Speed (4-link demo) | Near singularities | Best for |
|---|---|---|---|---|
| Analytic | closed-form geometry | instant, exact | handled explicitly | 2–3 links, 6-DOF arms with a spherical wrist |
| Jacobian transpose | $\Delta q = \alpha J^\top e$ | slow (23 iterations) | stable | simple / embedded |
| Pseudo-inverse | $\Delta q = J^{+} e$ | fast (7 iterations) | unstable, blows up | well-conditioned poses |
| **Damped least squares** | $\Delta q = J^\top (J J^\top + \lambda^2 I)^{-1} e$ | fast (7 iterations) | **robust** | general default for robots |
| CCD | rotate one joint at a time toward the target | medium (14 iterations) | stable | animation, games, long chains |
| Optimization (SQP, …) | $\min \lVert e \rVert^2$ subject to limits and collisions | slower | robust | constraints and extra objectives |

### Why IK is tricky

- **No solution:** the target is outside the workspace. Damped least squares still gets as close as it can.
- **Multiple solutions:** elbow up or down, wrist flip. Pick the one closest to the current pose and within joint limits.
- **Infinite solutions:** redundant arms (more joints than task dimensions) can use the extra freedom for secondary goals through null-space motion.
- **Singularities:** when the arm is fully stretched or folded, $J$ loses rank and $J^{-1}$ blows up. Damping fixes it.

![Solver comparison](docs/solvers.png)

## Workspace map: which points can the arm touch?

`examples/workspace_map.py` makes the arm try to touch every point of a 2 m × 2 m grid at 10 cm resolution (441 points), with the robot base at the centre:

- 🟢 **green**: reachable in a normal pose
- 🟡 **yellow**: reachable only in a (near) singular pose, with the arm fully stretched or folded so the Jacobian loses rank
- 🔴 **red**: cannot be reached

![Workspace sweep](docs/workspace.gif)

Set the number of links and their lengths at the top of the script (`LINK_LENGTHS = [0.7, 0.5]`), or on the command line:

```bash
python examples/workspace_map.py                       # 2-link arm, 0.7 m + 0.5 m
python examples/workspace_map.py --links 0.5 0.4 0.3   # 3-link arm
python examples/workspace_map.py --resolution 0.05     # 5 cm grid
python examples/workspace_map.py --no-gif --show       # final map in a window, no animation
```

Other settings in the script: `AREA_SIZE`, `BASE`, `TOUCH_TOL` (2 mm), `SINGULAR_TOL` (smallest singular value of J, 0.15 m/rad) and `RESTARTS` (random initial guesses tried before a point is marked red).

### Why robots avoid singularities

A singularity is a pose where the Jacobian $J$ loses rank, for a planar arm when it is fully stretched or fully folded. Robots should avoid working there because:

1. **A direction of motion is lost.** A fully stretched arm cannot move its tip further outward or inward along the arm; it can only move sideways.
2. **Joint speeds blow up.** IK computes $\Delta q = J^{-1} \Delta x$. Near a singularity $J^{-1}$ becomes huge, so a tiny tip motion needs very fast joint motion. That can exceed motor limits and make the arm jerk.
3. **Numerical IK becomes unstable.** The pseudo-inverse diverges, which is why damped least squares adds the damping term $\lambda$.
4. **Control gets worse.** Position and force are hard to control accurately in the lost direction.

**Two solutions is not a singularity.** Almost every reachable point of a 2-link arm has two solutions (elbow up and elbow down), and an arm with 3 or more links has infinitely many. The two ideas are connected, though: to switch from elbow up to elbow down, $\theta_2$ must pass through $0$ (stretched) or $\pi$ (folded), so the arm **must pass through a singularity**.

### Reading the map

| Color | Meaning | In practice |
|---|---|---|
| 🟢 Green | Reachable in a normal pose | Safe working area |
| 🟡 Yellow | Reachable only fully stretched or folded | **Reachable, but avoid**: don't place tasks here |
| 🔴 Red | Unreachable | Outside the workspace |

In real designs the safe area is usually chosen more conservatively than the green region. Raising `SINGULAR_TOL` (for example to `0.3`) widens the yellow band so it also marks points that are *close to* a singularity.

## Repository layout

```
ik/
  planar.py              # PlanarArm (FK, Jacobian), analytic 2-link IK,
                         # Jacobian transpose, pseudo-inverse, damped least squares, CCD
examples/
  compare_solvers.py     # convergence comparison + tracking animation
  workspace_map.py       # grid sweep: reachable / singular / unreachable points
docs/
  ik_diagram.svg         # the explanatory diagram
  make_diagram.py        # regenerates the diagram
  solvers.png / demo.gif / workspace_map.png / workspace.gif
tests/
  test_ik.py
```

## Quick start

```bash
pip install -r requirements.txt
python examples/compare_solvers.py     # prints a solver table, writes docs/solvers.png and docs/demo.gif
python -m pytest tests                 # optional
```

```python
import numpy as np
from ik import PlanarArm, two_link_ik, damped_least_squares

q = two_link_ik(1.0, 0.8, x=1.2, y=0.9, elbow_up=True)          # analytic

arm = PlanarArm([1.0, 0.8, 0.6, 0.4])
res = damped_least_squares(arm, target=[1.2, 1.6], q0=np.zeros(4))
print(res.q, res.success, res.iterations)
```

## References

- S. R. Buss, "Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares methods", 2004.
- K. M. Lynch and F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Ch. 6, Cambridge University Press, 2017.

## License

MIT
