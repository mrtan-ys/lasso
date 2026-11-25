import cvxpy as cp
import numpy as np
import pytest


def test_qp_and_rotated_socp_match_direct_lasso():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((30, 8))
    b = rng.standard_normal(30)
    lam = 0.2

    x_direct = cp.Variable(8)
    direct = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(A @ x_direct - b) + lam * cp.norm1(x_direct))
    )
    direct.solve()

    u = cp.Variable(8, nonneg=True)
    v = cp.Variable(8, nonneg=True)
    qp = cp.Problem(
        cp.Minimize(0.5 * cp.sum_squares(A @ (u - v) - b) + lam * cp.sum(u + v))
    )
    qp.solve()

    x = cp.Variable(8)
    z = cp.Variable(8)
    t = cp.Variable(nonneg=True)
    socp = cp.Problem(
        cp.Minimize(lam * cp.sum(z) + t),
        [
            cp.quad_over_lin(A @ x - b, 1) <= 2 * t,
            -z <= x,
            x <= z,
        ],
    )
    socp.solve()

    assert direct.status == cp.OPTIMAL
    assert qp.status == cp.OPTIMAL
    assert socp.status == cp.OPTIMAL
    assert qp.value == pytest.approx(direct.value, rel=1e-6, abs=1e-8)
    assert socp.value == pytest.approx(direct.value, rel=1e-6, abs=1e-8)
    np.testing.assert_allclose(u.value - v.value, x_direct.value, atol=1e-5)
    np.testing.assert_allclose(x.value, x_direct.value, atol=1e-5)
