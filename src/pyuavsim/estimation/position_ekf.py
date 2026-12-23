"""Estimate horizontal GPS position, ground velocity, heading and wind."""

import numpy as np

from ..environment.constants import EARTH_GRAVITY_CONSTANT as g
from ..math.angles import wrap_angle
from .ekf import ExtendedKalmanFilter


class PositionEKF:
    """Seven-state GPS smoother from uavbook Section 8.7.

    State: [pn, pe, Vg, course, wn, we, yaw].
    Input: [Va, q, r, roll, pitch].
    GPS measurement: [pn, pe, Vg, course], in meters, m/s and radians.
    The wind-triangle model assumes level flight and slowly varying wind.
    """

    min_groundspeed = 1.0  # Below this speed, course is poorly defined.

    def __init__(
        self,
        gps: np.ndarray,
        yaw: float,
        airspeed: float,
        *,
        Q: np.ndarray | None = None,
        P0: np.ndarray | None = None,
        R_gps: np.ndarray | None = None,
        R_wind: np.ndarray | None = None,
    ) -> None:
        """Initialize from the first GPS measurement, heading and airspeed."""
        gps = self._gps_vector(gps)
        if not np.isfinite(yaw) or not np.isfinite(airspeed) or airspeed < 0:
            raise ValueError("Heading and airspeed must be finite, with nonnegative airspeed.")
        pn, pe, Vg, course = gps
        if Vg > self.min_groundspeed:
            wn = Vg * np.cos(course) - airspeed * np.cos(yaw)
            we = Vg * np.sin(course) - airspeed * np.sin(yaw)
        else:
            course = yaw
            wn = we = 0.0

        # Continuous process-noise density and discrete measurement variances.
        if Q is None:
            process_std = np.array([0.05, 0.05, 0.3, np.deg2rad(3), 0.05, 0.05, np.deg2rad(0.5)])
            Q = np.diag(process_std**2)
        if P0 is None:
            course_std = np.deg2rad(2) if Vg > self.min_groundspeed else np.pi
            initial_std = np.array([3.0, 3.0, 0.2, course_std, 3.0, 3.0, np.deg2rad(5)])
            P0 = np.diag(initial_std**2)
        if R_gps is None:
            gps_std = np.array([3.0, 3.0, 0.05, np.deg2rad(0.25)])
            R_gps = np.diag(gps_std**2)
        self.R_gps = np.array(R_gps, dtype=float, copy=True)
        self.R_wind = np.array(R_wind if R_wind is not None else np.eye(2), dtype=float, copy=True)
        if self.R_gps.shape != (4, 4) or self.R_wind.shape != (2, 2):
            raise ValueError("GPS and wind covariance matrices must have shapes (4, 4) and (2, 2).")
        self.ekf = ExtendedKalmanFilter(
            f=self.f,
            Q=Q,
            x0=np.array([pn, pe, Vg, course, wn, we, yaw]),
            P0=P0,
            F_jac=self.F_jacobian,
        )

    def f(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Propagate horizontal motion, course and heading."""
        _, _, Vg, course, wn, we, yaw = x
        Va, q, r, roll, pitch = u
        yaw_dot = (q * np.sin(roll) + r * np.cos(roll)) / np.cos(pitch)

        Vg_dot = course_dot = 0.0
        if Vg > self.min_groundspeed:
            Vg_dot = Va * yaw_dot * (we * np.cos(yaw) - wn * np.sin(yaw)) / Vg
            course_dot = g / Vg * np.tan(roll) * np.cos(course - yaw)

        return np.array([
            Vg * np.cos(course), Vg * np.sin(course),
            Vg_dot, course_dot, 0.0, 0.0, yaw_dot,
        ])

    def F_jacobian(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Return the state Jacobian of the propagation model."""
        _, _, Vg, course, wn, we, yaw = x
        Va, q, r, roll, pitch = u
        sx, cx = np.sin(course), np.cos(course)
        F = np.zeros((7, 7))
        F[0, 2:4] = [cx, -Vg * sx]
        F[1, 2:4] = [sx, Vg * cx]
        if Vg > self.min_groundspeed:
            sy, cy = np.sin(yaw), np.cos(yaw)
            yaw_dot = (q * np.sin(roll) + r * np.cos(roll)) / np.cos(pitch)
            speed_factor = Va * yaw_dot / Vg
            course_factor = g * np.tan(roll) / Vg
            Vg_dot = speed_factor * (we * cy - wn * sy)
            course_dot = course_factor * np.cos(course - yaw)
            F[2, 2] = -Vg_dot / Vg
            F[2, 4:7] = [-speed_factor * sy, speed_factor * cy, -speed_factor * (wn * cy + we * sy)]
            F[3, 2] = -course_dot / Vg
            F[3, 3] = -course_factor * np.sin(course - yaw)
            F[3, 6] = -F[3, 3]
        return F

    def h_gps(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Predict north, east, horizontal ground speed and course measurements."""
        return x[:4]

    def H_gps(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.eye(4, 7)

    def h_wind(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Predict the zero-valued horizontal wind-triangle pseudo-measurements."""
        _, _, Vg, course, wn, we, yaw = x
        Va = u[0]
        return np.array([
            Va * np.cos(yaw) + wn - Vg * np.cos(course),
            Va * np.sin(yaw) + we - Vg * np.sin(course),
        ])

    def H_wind(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        _, _, Vg, course, _, _, yaw = x
        Va = u[0]
        sx, cx = np.sin(course), np.cos(course)
        sy, cy = np.sin(yaw), np.cos(yaw)
        return np.array([
            [0, 0, -cx, Vg * sx, 1, 0, -Va * sy],
            [0, 0, -sx, -Vg * cx, 0, 1, Va * cy],
        ])

    def reset(self) -> None:
        """Restore the initial navigation state and covariance."""
        self.ekf.reset()

    def _gps_vector(self, gps: np.ndarray) -> np.ndarray:
        """Validate the GPS vector; course may be undefined at low speed."""
        gps = np.array(gps, dtype=float, copy=True)
        if gps.shape != (4,) or not np.isfinite(gps[:3]).all():
            raise ValueError("GPS must contain valid pn, pe, ground speed and course measurements.")
        gps[2] = max(gps[2], 0.0)
        if gps[2] > self.min_groundspeed and not np.isfinite(gps[3]):
            raise ValueError("GPS course must be finite when ground speed is above the minimum.")
        return gps

    def _limit_groundspeed(self) -> np.ndarray:
        self.ekf.x[2] = max(self.ekf.x[2], 0.0)
        return self.ekf.x

    def predict(self, u: np.ndarray, dt: float) -> np.ndarray:
        """Predict navigation state over dt seconds."""
        self.ekf.predict(u, dt)
        return self._limit_groundspeed()

    def update_gps(self, z: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Correct with a newly delivered GPS measurement; course is in radians."""
        z = self._gps_vector(z)
        if z[2] > self.min_groundspeed:
            z[3] = wrap_angle(z[3], self.ekf.x[3])
            self.ekf.update(z, u, self.h_gps, self.R_gps, self.H_gps)
        else:
            # GPS course is unreliable near zero ground speed.
            self.ekf.update(
                z[:3], u, lambda x, u: self.h_gps(x, u)[:3],
                self.R_gps[:3, :3], lambda x, u: self.H_gps(x, u)[:3],
            )
        return self._limit_groundspeed()

    def update_wind(self, u: np.ndarray) -> np.ndarray:
        """Apply the wind triangle independently of GPS measurement arrivals."""
        if self.ekf.x[2] > self.min_groundspeed:
            self.ekf.update(np.zeros(2), u, self.h_wind, self.R_wind, self.H_wind)
        return self._limit_groundspeed()
