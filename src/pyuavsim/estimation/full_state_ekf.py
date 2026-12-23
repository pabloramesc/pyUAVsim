"""Coupled inertial navigation EKF following uavbook section 8.10."""

import numpy as np

from ..environment.constants import EARTH_GRAVITY_CONSTANT as g
from ..environment.isa import isa_density, isa_pressure
from ..math.angles import wrap_angle, wrap_angle_2pi
from ..math.kinematics import euler_kinematics
from ..math.rotation import rot_matrix_zyx
from ..sensors.sensor_reading import StandardSensorReadings
from .ekf import ExtendedKalmanFilter
from .estimation_filter import EstimatedState, EstimationFilter
from .model_inversion import ModelInversionFilter


class FullStateEKF(EstimationFilter):
    """Estimate NED position, body velocity, Euler angles, gyro bias and wind.

    The 14-state formulation assumes calibrated accelerometers and horizontal
    wind. Gyroscopes and accelerometers drive the inertial propagation model.
    Pressure, GPS, compass and zero lateral airspeed provide corrections.
    """

    def __init__(self) -> None:
        # Continuous process noise densities allow for imperfect dynamics
        # and slowly changing gyro biases and wind.
        self.Q = np.diag(np.r_[
            [0.01] * 3, [0.12] * 3, np.deg2rad([0.1] * 3),
            np.deg2rad([0.005] * 3), [0.04] * 2,
        ] ** 2)
        self.Qu = np.diag(np.r_[
            np.deg2rad([0.015] * 3), [250e-6 * g] * 3,
        ] ** 2)
        self.R_baro = np.array([[0.125**2]])  # kPa
        self.R_airspeed = np.array([[0.020**2]])  # kPa
        self.R_compass = np.array([[np.deg2rad(3.0)**2]])
        self.R_gps = np.diag(np.array([0.8, 0.8, 1.0, 0.1, 0.1]) ** 2)
        self.R_sideslip = np.array([[0.5**2]])  # (m/s)^2
        self.reset()

    def reset(self) -> None:
        self.ekf: ExtendedKalmanFilter | None = None
        self._input = np.zeros(6)
        self._sample_times: dict[str, float] = {}

    @property
    def horizontal_wind(self) -> np.ndarray:
        """Estimated north and east wind components in m/s."""
        if self.ekf is None:
            raise RuntimeError("The estimator has not been initialized.")
        return self.ekf.x[12:14].copy()

    @staticmethod
    def f(x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Inertial propagation with bias-corrected gyro and specific force."""
        velocity = x[3:6]
        angles = x[6:9]
        omega = u[:3] - x[9:12]
        R = rot_matrix_zyx(angles)
        return np.r_[
            R.T @ velocity,
            np.cross(velocity, omega) + u[3:6] + R @ [0.0, 0.0, g],
            euler_kinematics(angles) @ omega,
            np.zeros(5),
        ]

    @staticmethod
    def _air_velocity(x: np.ndarray) -> np.ndarray:
        return x[3:6] - rot_matrix_zyx(x[6:9]) @ np.r_[x[12:14], 0.0]

    @staticmethod
    def h_baro(x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.array([isa_pressure(-x[2]) / 1000.0])

    @classmethod
    def h_airspeed(cls, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        air_velocity = cls._air_velocity(x)
        return np.array([0.5 * isa_density(-x[2]) * (air_velocity @ air_velocity) / 1000.0])

    @staticmethod
    def h_compass(x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return x[8:9]

    @staticmethod
    def h_gps(x: np.ndarray, u: np.ndarray) -> np.ndarray:
        velocity_ned = rot_matrix_zyx(x[6:9]).T @ x[3:6]
        return np.r_[x[:3], velocity_ned[:2]]

    @classmethod
    def h_sideslip(cls, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return cls._air_velocity(x)[1:2]

    @staticmethod
    def _gps_measurement(readings: StandardSensorReadings) -> np.ndarray:
        # Horizontal velocity components avoid the course singularity at rest.
        pn, pe, altitude, speed, course = readings.gps.data
        course = np.deg2rad(course) if np.isfinite(course) else 0.0
        speed = max(speed, 0.0)
        return np.array([pn, pe, -altitude, speed * np.cos(course), speed * np.sin(course)])

    def _initialize(self, readings: StandardSensorReadings, dt: float) -> None:
        initial = ModelInversionFilter().update(readings, dt)
        gps = self._gps_measurement(readings)
        angles = initial.attitude_angles
        velocity_ned = np.r_[gps[3:5], 0.0]
        R = rot_matrix_zyx(angles)
        wind = velocity_ned[:2] - initial.airspeed * R.T[:2, 0]
        x = np.r_[gps[:3], R @ velocity_ned, angles, np.zeros(3), wind]
        P = np.diag(np.r_[
            [1.0] * 3, [2.0] * 3, np.deg2rad([15.0, 10.0, 5.0]),
            np.deg2rad([0.5] * 3), [3.0] * 2,
        ] ** 2)
        self.ekf = ExtendedKalmanFilter(self.f, self.Q, x, P)
        self._sample_times = {
            name: getattr(readings, name).sample_time
            for name in ("gyro", "accel", "baro", "airspeed", "compass", "gps")
        }
        self._input = np.r_[np.deg2rad(readings.gyro.data), readings.accel.data * g]

    def _predict(self, dt: float) -> None:
        # Map gyro and accelerometer input noise into the state covariance.
        x = self.ekf.x
        G = np.zeros((14, 6))
        G[3:6, :3] = np.cross(x[3:6], np.eye(3)).T
        G[3:6, 3:] = np.eye(3)
        G[6:9, :3] = euler_kinematics(x[6:9])
        self.ekf.Q = self.Q + G @ self.Qu @ G.T
        self.ekf.predict(self._input, dt)

    def update(self, readings: StandardSensorReadings, dt: float) -> EstimatedState:
        if not 0.0 < dt < float("inf"):
            raise ValueError("dt must be finite and positive.")
        if self.ekf is None:
            self._initialize(readings, dt)
        else:
            self._predict(dt)
            for name, value, indices in (
                ("gyro", np.deg2rad(readings.gyro.data), slice(0, 3)),
                ("accel", readings.accel.data * g, slice(3, 6)),
            ):
                if getattr(readings, name).sample_time > self._sample_times[name]:
                    self._input[indices] = value
                    self._sample_times[name] = getattr(readings, name).sample_time

            # Correct each sensor sample once at its own delivery rate.
            for name, h, covariance, measurement in (
                ("baro", self.h_baro, self.R_baro, readings.baro.data),
                ("airspeed", self.h_airspeed, self.R_airspeed, readings.airspeed.data),
                ("compass", self.h_compass, self.R_compass,
                 wrap_angle(np.deg2rad(readings.compass.data), self.ekf.x[8])),
                ("gps", self.h_gps, self.R_gps, self._gps_measurement(readings)),
            ):
                sample_time = getattr(readings, name).sample_time
                if sample_time > self._sample_times[name]:
                    self.ekf.update(measurement, self._input, h, covariance)
                    self._sample_times[name] = sample_time
                    if name == "airspeed":
                        self.ekf.update(np.zeros(1), self._input, self.h_sideslip, self.R_sideslip)

        x = self.ekf.x
        roll, pitch, yaw = x[6:9]
        p, q, r = self._input[:3] - x[9:12]
        pn, pe, pd = x[:3]
        vn, ve = self.h_gps(x, self._input)[3:5]
        return EstimatedState(
            roll=roll, pitch=pitch, yaw=wrap_angle_2pi(yaw),
            p=p, q=q, r=r, airspeed=np.linalg.norm(self._air_velocity(x)),
            altitude=-pd, pn=pn, pe=pe, pd=pd,
            groundspeed=np.hypot(vn, ve),
            course_angle=wrap_angle_2pi(np.arctan2(ve, vn)),
        )
