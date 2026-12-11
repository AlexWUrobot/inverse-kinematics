"""Inverse kinematics for planar serial-link arms.

Forward kinematics (FK):  joint angles q  ->  end-effector pose x = f(q)
Inverse kinematics (IK):  desired pose x* ->  joint angles q with f(q) = x*

Included solvers
  * two_link_ik          closed-form (analytic) solution, elbow-up / elbow-down
  * jacobian_transpose   q += alpha * J^T e
  * jacobian_pinv        q += J^+ e                    (Gauss-Newton)
  * damped_least_squares q += J^T (J J^T + lambda^2 I)^-1 e   (Levenberg-Marquardt)
  * ccd                  Cyclic Coordinate Descent, one joint at a time
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np


class PlanarArm:
    """N-link planar arm with revolute joints. Task space is the (x, y) tip position."""

    def __init__(self, link_lengths: Sequence[float],
                 joint_limits: Optional[Sequence[Sequence[float]]] = None):
        self.L = np.asarray(link_lengths, dtype=float)
        self.n = len(self.L)
        self.limits = None if joint_limits is None else np.asarray(joint_limits, float)

    @property
    def reach(self) -> float:
        return float(self.L.sum())

    def joint_positions(self, q: np.ndarray) -> np.ndarray:
        """Positions of base, every joint and the tip: [n+1, 2]."""
        angles = np.cumsum(q)
        steps = np.stack([self.L * np.cos(angles), self.L * np.sin(angles)], axis=1)
        return np.vstack([np.zeros(2), np.cumsum(steps, axis=0)])

    def fk(self, q: np.ndarray) -> np.ndarray:
        """Forward kinematics: tip position [2]."""
        return self.joint_positions(q)[-1]

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Geometric Jacobian d(tip)/dq: [2, n].

        Column i = z x (p_tip - p_i): rotating joint i moves the tip
        perpendicular to the line from joint i to the tip.
        """
        p = self.joint_positions(q)
        r = p[-1] - p[:-1]                     # [n, 2] joint -> tip
        return np.stack([-r[:, 1], r[:, 0]])   # [2, n]

    def min_singular_value(self, q: np.ndarray) -> float:
        """Smallest singular value of J [m/rad]. 0 means singular (arm stretched/folded)."""
        return float(np.linalg.svd(self.jacobian(q), compute_uv=False)[-1])

    def clamp(self, q: np.ndarray) -> np.ndarray:
        if self.limits is None:
            return q
        return np.clip(q, self.limits[:, 0], self.limits[:, 1])


# --------------------------------------------------------------------------- analytic
def two_link_ik(l1: float, l2: float, x: float, y: float, elbow_up: bool = True):
    """Closed-form IK for a 2-link arm. Returns (q1, q2) or None if unreachable.

    Law of cosines:  cos(q2) = (x^2 + y^2 - l1^2 - l2^2) / (2 l1 l2)
                     q1 = atan2(y, x) - atan2(l2 sin q2, l1 + l2 cos q2)
    Two solutions (elbow up / elbow down) come from the sign of sin(q2).
    """
    c2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    if abs(c2) > 1 + 1e-12:
        return None
    c2 = np.clip(c2, -1.0, 1.0)
    s2 = np.sqrt(1 - c2 * c2) * (-1 if elbow_up else 1)
    q2 = np.arctan2(s2, c2)
    q1 = np.arctan2(y, x) - np.arctan2(l2 * s2, l1 + l2 * c2)
    return np.array([q1, q2])


# --------------------------------------------------------------------------- numerical
@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    iterations: int
    error: float
    history: List[np.ndarray] = field(default_factory=list)


def _iterate(arm, target, q0, step_fn, tol, max_iter, max_step=0.3):
    q = np.array(q0, dtype=float)
    hist = [q.copy()]
    for it in range(1, max_iter + 1):
        e = target - arm.fk(q)
        if np.linalg.norm(e) < tol:
            return IKResult(q, True, it - 1, float(np.linalg.norm(e)), hist)
        dq = step_fn(arm.jacobian(q), e)
        norm = np.linalg.norm(dq)
        if norm > max_step:                    # limit step size for stability
            dq *= max_step / norm
        q = arm.clamp(q + dq)
        hist.append(q.copy())
    e = np.linalg.norm(target - arm.fk(q))
    return IKResult(q, e < tol, max_iter, float(e), hist)


def jacobian_transpose(arm, target, q0, alpha=None, tol=1e-4, max_iter=500):
    """q += alpha J^T e. Cheap, no matrix inverse, but slow to converge."""
    def step(J, e):
        a = alpha
        if a is None:                          # optimal step along J^T e (Buss 2004)
            JJe = J @ J.T @ e
            a = float(e @ JJe / (JJe @ JJe + 1e-12))
        return a * J.T @ e
    return _iterate(arm, np.asarray(target, float), q0, step, tol, max_iter)


def jacobian_pinv(arm, target, q0, tol=1e-4, max_iter=200):
    """q += J^+ e. Fast (quadratic) convergence, but blows up near singularities."""
    return _iterate(arm, np.asarray(target, float), q0,
                    lambda J, e: np.linalg.pinv(J) @ e, tol, max_iter)


def damped_least_squares(arm, target, q0, damping=0.1, tol=1e-4, max_iter=200):
    """q += J^T (J J^T + lambda^2 I)^-1 e. Robust near singularities and unreachable targets."""
    def step(J, e):
        m = J.shape[0]
        return J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(m), e)
    return _iterate(arm, np.asarray(target, float), q0, step, tol, max_iter)


def ccd(arm, target, q0, tol=1e-4, max_iter=200):
    """Cyclic Coordinate Descent: from the last joint to the first, rotate each joint
    so the tip points at the target. Very simple and popular in animation / games."""
    target = np.asarray(target, float)
    q = np.array(q0, dtype=float)
    hist = [q.copy()]
    for it in range(1, max_iter + 1):
        for i in reversed(range(arm.n)):
            p = arm.joint_positions(q)
            to_tip, to_tgt = p[-1] - p[i], target - p[i]
            q[i] += np.arctan2(to_tip[0] * to_tgt[1] - to_tip[1] * to_tgt[0], to_tip @ to_tgt)
            q = arm.clamp(q)
        hist.append(q.copy())
        err = np.linalg.norm(target - arm.fk(q))
        if err < tol:
            return IKResult(q, True, it, float(err), hist)
    return IKResult(q, False, max_iter, float(np.linalg.norm(target - arm.fk(q))), hist)


SOLVERS = {
    "Jacobian transpose": jacobian_transpose,
    "Pseudo-inverse": jacobian_pinv,
    "Damped least squares": damped_least_squares,
    "CCD": ccd,
}
