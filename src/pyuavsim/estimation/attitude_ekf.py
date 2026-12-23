"""Estimate roll and pitch using the uavbook attitude EKF."""

import numpy as np

from ..environment.constants import EARTH_GRAVITY_CONSTANT as g
from .ekf import ExtendedKalmanFilter


class AttitudeEKF:
    """Estimate roll and pitch (rad) from angular rates (rad/s), airspeed (m/s)
    and accelerometer specific force (m/s²), following uavbook Section 8.6.

    The process model uses Euler-angle kinematics. The accelerometer model
    assumes approximately steady flight, small sideslip and alpha near pitch.
    """

    def __init__(
        self,
        accel_noise_std: float = 0.1,
        gyro_noise_std: float = 0.01,
        *,
        x0: np.ndarray | None = None,
        P0: np.ndarray | None = None,
    ) -> None:
        """Configure measurement noise (m/s²) and process noise (rad/√s)."""
        self.R = np.eye(3) * accel_noise_std**2
        self.ekf = ExtendedKalmanFilter(
            f=self.f,
            Q=np.eye(2) * gyro_noise_std**2,
            P0=np.eye(2) * 0.1 if P0 is None else P0,
            x0=np.zeros(2) if x0 is None else x0,
            F_jac=self.F_jacobian,
        )

    def f(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Return the roll and pitch rates from the body angular rates."""
        roll, pitch = x
        p, q, r, _ = u
        sr, cr, tp = np.sin(roll), np.cos(roll), np.tan(pitch)
        return np.array(
            [
                p + q * sr * tp + r * cr * tp,
                q * cr - r * sr,
            ]
        )

    def h(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Predict body-frame specific force for steady, small-sideslip flight."""
        roll, pitch = x
        p, q, r, Va = u
        sr, cr = np.sin(roll), np.cos(roll)
        sp, cp = np.sin(pitch), np.cos(pitch)
        return np.array(
            [
                q * Va * sp + g * sp,
                r * Va * cp - p * Va * sp - g * cp * sr,
                -q * Va * cp - g * cp * cr,
            ]
        )

    def F_jacobian(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        roll, pitch = x
        _, q, r, _ = u
        sr, cr, tp = np.sin(roll), np.cos(roll), np.tan(pitch)
        sec2p = 1 / (np.cos(pitch) ** 2)
        return np.array(
            [
                [q * cr * tp - r * sr * tp, (q * sr + r * cr) * sec2p],
                [-q * sr - r * cr, 0],
            ]
        )

    def H_jacobian(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        roll, pitch = x
        p, q, r, Va = u
        sr, cr = np.sin(roll), np.cos(roll)
        sp, cp = np.sin(pitch), np.cos(pitch)
        return np.array(
            [
                [0, q * Va * cp + g * cp],
                [-g * cp * cr, -r * Va * sp - p * Va * cp + g * sp * sr],
                [g * cp * sr, (q * Va + g * cr) * sp],
            ]
        )

    def reset(self) -> None:
        """Restore the initial attitude and covariance."""
        self.ekf.reset()

    def predict(self, u: np.ndarray, dt: float) -> np.ndarray:
        """Propagate attitude using the latest available angular rates."""
        return self.ekf.predict(u, dt)

    def update(self, z: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Correct attitude with a new accelerometer measurement in m/s²."""
        return self.ekf.update(z, u, self.h, self.R, self.H_jacobian)
