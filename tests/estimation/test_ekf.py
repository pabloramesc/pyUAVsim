"""Validate the generic continuous-discrete EKF independently of aircraft models."""

import numpy as np
import pytest

from pyuavsim.estimation.ekf import ExtendedKalmanFilter


def stationary_filter(Q=None):
    return ExtendedKalmanFilter(
        f=lambda x, u: np.zeros_like(x),
        Q=np.eye(2) if Q is None else Q,
        x0=np.array([1.0, 2.0]),
        P0=np.diag([2.0, 4.0]),
    )


def test_ekf_predict_linear_model():
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    Q = np.diag([0.1, 0.2])
    P0 = np.diag([1.0, 2.0])
    ekf = ExtendedKalmanFilter(lambda x, u: A @ x + [0.0, u[0]], Q, [1.0, 2.0], P0)
    dt = 0.25

    predicted = ekf.predict(np.array([4.0]), dt)

    Fd = np.eye(2) + A * dt
    np.testing.assert_allclose(predicted, [1.5, 3.0])
    np.testing.assert_allclose(ekf.P, Fd @ P0 @ Fd.T + Q * dt, atol=1e-8)
    assert predicted.shape == (2,)


def test_ekf_updates_with_different_measurement_models():
    ekf = stationary_filter()
    u = np.empty(0)
    updated = ekf.update([3.0], u, lambda x, u: x[:1], [[1.0]])
    np.testing.assert_allclose(updated, [7.0 / 3.0, 2.0], atol=1e-8)
    np.testing.assert_allclose(ekf.P, np.diag([2.0 / 3.0, 4.0]), atol=1e-8)

    # A second sensor independently measures both states at the same time.
    updated = ekf.update([4.0, 5.0], u, lambda x, u: x, np.diag([1.0, 2.0]))
    np.testing.assert_allclose(updated, [3.0, 4.0], atol=1e-8)
    np.testing.assert_allclose(ekf.P, np.diag([0.4, 4.0 / 3.0]), atol=1e-8)


def test_ekf_process_noise_scales_with_elapsed_time():
    Q = np.diag([0.2, 0.3])
    ekf = stationary_filter(Q)
    initial_covariance = ekf.P.copy()
    for dt in (0.01, 0.15, 0.24):
        ekf.predict(np.empty(0), dt)
    np.testing.assert_allclose(ekf.P, initial_covariance + Q * 0.40)
    np.testing.assert_allclose(ekf.x, [1.0, 2.0])


def test_ekf_numerical_and_analytic_jacobians_agree():
    def f(x, u):
        return np.array([np.sin(x[0]) + u[0], x[0] * x[1]])

    def F(x, u):
        return np.array([[np.cos(x[0]), 0.0], [x[1], x[0]]])

    def h(x, u):
        return np.array([x[0] ** 2 + np.sin(x[1])])

    def H(x, u):
        return np.array([[2.0 * x[0], np.cos(x[1])]])

    args = (f, np.eye(2) * 0.01, np.array([0.4, -0.3]), np.eye(2))
    numeric = ExtendedKalmanFilter(*args)
    analytic = ExtendedKalmanFilter(*args, F_jac=F)
    u = np.array([0.2])
    numeric.predict(u, 0.1)
    analytic.predict(u, 0.1)
    np.testing.assert_allclose(numeric.P, analytic.P, atol=1e-6)

    numeric.update([0.5], u, h, [[0.1]])
    analytic.update([0.5], u, h, [[0.1]], H_jac=H)
    np.testing.assert_allclose(numeric.x, analytic.x, atol=1e-6)
    np.testing.assert_allclose(numeric.P, analytic.P, atol=1e-6)


def test_ekf_covariance_remains_symmetric_and_positive_semidefinite():
    ekf = stationary_filter(np.eye(2) * 0.1)
    u = np.empty(0)
    for _ in range(100):
        ekf.predict(u, 0.01)
        ekf.update([1.2], u, lambda x, u: np.array([x[0] + x[1]]), [[0.001]])
        np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-12)
        assert np.min(np.linalg.eigvalsh(ekf.P)) >= 0.0


def test_ekf_reset_restores_independent_initial_state_and_covariance():
    x0 = np.array([1.0, 2.0])
    P0 = np.eye(2)
    ekf = ExtendedKalmanFilter(lambda x, u: x, np.eye(2), x0, P0)
    x0[:] = 0.0
    P0[:] = 0.0
    ekf.predict(np.empty(0), 0.1)
    ekf.update([3.0], np.empty(0), lambda x, u: x[:1], [[1.0]])
    ekf.reset()
    np.testing.assert_allclose(ekf.x, [1.0, 2.0])
    np.testing.assert_allclose(ekf.P, np.eye(2))
    ekf.x[:] = 5.0
    ekf.P[:] = 5.0
    ekf.reset()
    np.testing.assert_allclose(ekf.x, [1.0, 2.0])
    np.testing.assert_allclose(ekf.P, np.eye(2))


@pytest.mark.parametrize("dt", [0.0, -0.1, np.inf, np.nan])
def test_ekf_rejects_invalid_timestep(dt):
    ekf = stationary_filter()
    with pytest.raises(ValueError, match="dt"):
        ekf.predict(np.empty(0), dt)


def test_ekf_rejects_column_vectors():
    with pytest.raises(ValueError, match="one-dimensional"):
        ExtendedKalmanFilter(lambda x, u: x, np.eye(2), np.zeros((2, 1)), np.eye(2))

    ekf = stationary_filter()
    with pytest.raises(ValueError, match="one-dimensional"):
        ekf.update(np.zeros((1, 1)), np.empty(0), lambda x, u: x[:1], [[1.0]])
