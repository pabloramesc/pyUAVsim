"""Continuous-discrete extended Kalman filter for nonlinear systems."""

from typing import Callable

import numpy as np
from numpy.typing import NDArray

from ..math.numeric_differentiation import jacobian

FloatArray = NDArray[np.floating]
Array2Array = Callable[[FloatArray, FloatArray], FloatArray]


class ExtendedKalmanFilter:
    """Estimate a continuous state from discrete, possibly asynchronous measurements.

    State, input and measurement vectors are one-dimensional. Q is the
    continuous-time process noise covariance density, while each measurement
    has its own discrete covariance R.
    """

    def __init__(
        self,
        f: Array2Array,
        Q: FloatArray,
        x0: FloatArray,
        P0: FloatArray,
        F_jac: Array2Array | None = None,
    ) -> None:
        """Initialize the state, covariance and nonlinear process model f(x, u)."""
        self.f = f
        self.F_jac = F_jac
        self.Q = np.array(Q, dtype=float, copy=True)
        self._x0 = np.array(x0, dtype=float, copy=True)
        self._P0 = np.array(P0, dtype=float, copy=True)
        if self._x0.ndim != 1 or self._x0.size == 0:
            raise ValueError("Initial state must be a nonempty one-dimensional vector.")
        shape = (self._x0.size, self._x0.size)
        if self.Q.shape != shape or self._P0.shape != shape:
            raise ValueError("Q and P0 must be square matrices matching the state dimension.")
        self.reset()

    def reset(self) -> None:
        """Restore the initial state estimate and covariance."""
        self.x = self._x0.copy()
        self.P = self._P0.copy()

    def predict(self, u: FloatArray, dt: float) -> FloatArray:
        """Propagate the nonlinear state and covariance over dt seconds."""
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive.")
        u = np.asarray(u, dtype=float)
        if u.ndim != 1:
            raise ValueError("Input must be a one-dimensional vector.")

        x_dot = np.asarray(self.f(self.x, u), dtype=float)
        if x_dot.shape != self.x.shape:
            raise ValueError("Process model output must match the state vector shape.")
        if self.F_jac is None:
            F = jacobian(lambda x: np.asarray(self.f(x, u), dtype=float), self.x)
        else:
            F = np.asarray(self.F_jac(self.x, u), dtype=float)
        if F.shape != self.P.shape:
            raise ValueError("Process Jacobian must match the state covariance shape.")

        # Linearize at the beginning of the Euler prediction interval.
        Fd = np.eye(self.x.size) + F * dt + 0.5 * (F @ F) * dt**2
        self.x = self.x + x_dot * dt
        self.P = Fd @ self.P @ Fd.T + self.Q * dt
        self.P = 0.5 * (self.P + self.P.T)
        return self.x

    def update(
        self,
        z: FloatArray,
        u: FloatArray,
        h: Array2Array,
        R: FloatArray,
        H_jac: Array2Array | None = None,
    ) -> FloatArray:
        """Correct the state using measurement model h(x, u) and covariance R."""
        z = np.asarray(z, dtype=float)
        u = np.asarray(u, dtype=float)
        R = np.asarray(R, dtype=float)
        if z.ndim != 1 or u.ndim != 1:
            raise ValueError("Measurement and input must be one-dimensional vectors.")
        if R.shape != (z.size, z.size):
            raise ValueError("R must be a square matrix matching the measurement dimension.")

        predicted = np.asarray(h(self.x, u), dtype=float)
        if predicted.shape != z.shape:
            raise ValueError("Measurement model output must match the measurement vector shape.")
        if H_jac is None:
            H = jacobian(lambda x: np.asarray(h(x, u), dtype=float), self.x)
        else:
            H = np.asarray(H_jac(self.x, u), dtype=float)
        if H.shape != (z.size, self.x.size):
            raise ValueError("Measurement Jacobian must match the measurement and state dimensions.")

        PHt = self.P @ H.T
        S = H @ PHt + R
        K = np.linalg.solve(S.T, PHt.T).T
        self.x = self.x + K @ (z - predicted)

        # Joseph form preserves positive semidefiniteness under finite precision.
        I_KH = np.eye(self.x.size) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return self.x
