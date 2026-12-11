import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ik import PlanarArm, two_link_ik, SOLVERS  # noqa: E402


@pytest.mark.parametrize("elbow_up", [True, False])
def test_two_link_analytic_matches_fk(elbow_up):
    arm = PlanarArm([1.0, 0.7])
    rng = np.random.default_rng(0)
    for _ in range(50):
        q_true = rng.uniform(-np.pi, np.pi, 2)
        x = arm.fk(q_true)
        q = two_link_ik(1.0, 0.7, *x, elbow_up=elbow_up)
        assert np.allclose(arm.fk(q), x, atol=1e-9)


def test_two_link_unreachable():
    assert two_link_ik(1.0, 0.7, 3.0, 0.0) is None


def test_jacobian_matches_finite_difference():
    arm = PlanarArm([1.0, 0.8, 0.5, 0.3])
    q = np.array([0.3, -0.5, 0.9, 0.2])
    eps = 1e-6
    J_fd = np.stack([(arm.fk(q + eps * np.eye(4)[i]) - arm.fk(q - eps * np.eye(4)[i])) / (2 * eps)
                     for i in range(4)], axis=1)
    assert np.allclose(arm.jacobian(q), J_fd, atol=1e-6)


@pytest.mark.parametrize("name", list(SOLVERS))
def test_numerical_solvers_reach_target(name):
    arm = PlanarArm([1.0, 0.8, 0.6, 0.4])
    target = np.array([1.2, 1.4])
    res = SOLVERS[name](arm, target, np.full(4, 0.2), tol=1e-3, max_iter=2000)
    assert res.success, (name, res.error)
    assert np.linalg.norm(arm.fk(res.q) - target) < 1e-3


def test_singularity_when_stretched_or_folded():
    arm = PlanarArm([0.7, 0.5])
    assert arm.min_singular_value(np.array([0.4, 0.0])) < 1e-9        # stretched
    assert arm.min_singular_value(np.array([0.4, np.pi])) < 1e-9      # folded
    assert arm.min_singular_value(np.array([0.4, 1.2])) > 0.15        # normal pose
