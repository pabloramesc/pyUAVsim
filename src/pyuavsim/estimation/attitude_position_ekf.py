"""Combine the attitude and position EKFs with sensor model inversion."""

from dataclasses import replace

import numpy as np

from ..environment.constants import EARTH_GRAVITY_CONSTANT as g
from ..math.angles import wrap_angle_2pi
from ..sensors.sensor_reading import StandardSensorReadings
from .attitude_ekf import AttitudeEKF
from .estimation_filter import EstimatedState, EstimationFilter
from .model_inversion import ModelInversionFilter
from .position_ekf import PositionEKF


class AttitudePositionEKF(EstimationFilter):
    """Estimate attitude, navigation state and air data from standard sensors.

    Inputs to the two EKFs come from model inversion. Accelerometer and GPS
    corrections use each delivered sample once, while prediction and wind
    triangle corrections run at the estimator timestep.
    """

    def __init__(self) -> None:
        self.inversion = ModelInversionFilter()
        self.reset()

    def reset(self) -> None:
        """Clear the filters and their measurement history."""
        self.inversion.reset()
        self.attitude_ekf: AttitudeEKF | None = None
        self.position_ekf: PositionEKF | None = None
        self._previous_attitude_input: np.ndarray | None = None
        self._previous_position_input: np.ndarray | None = None
        self._accel_time = -np.inf
        self._gps_time = -np.inf

    @property
    def horizontal_wind(self) -> np.ndarray:
        """Estimated north and east wind components in m/s."""
        if self.position_ekf is None:
            raise RuntimeError("The estimator has not been initialized.")
        return self.position_ekf.ekf.x[4:6].copy()

    def update(self, readings: StandardSensorReadings, dt: float) -> EstimatedState:
        """Initialize from the first samples or advance the estimator by dt seconds."""
        direct = self.inversion.update(readings, dt)
        attitude_input = np.r_[direct.angular_rates, direct.airspeed]
        if self.attitude_ekf is None:
            attitude_ekf = AttitudeEKF(x0=direct.attitude_angles[:2])
            position_ekf = PositionEKF(self._gps_vector(readings), direct.yaw, direct.airspeed)
            self.attitude_ekf = attitude_ekf
            self.position_ekf = position_ekf
            self._accel_time = readings.accel.sample_time
            self._gps_time = readings.gps.sample_time
        else:
            assert self._previous_attitude_input is not None
            self.attitude_ekf.predict(self._previous_attitude_input, dt)
            if readings.accel.sample_time > self._accel_time:
                self.attitude_ekf.update(readings.accel.data * g, attitude_input)
                self._accel_time = readings.accel.sample_time

        attitude = self.attitude_ekf.ekf.x
        position_input = np.r_[direct.airspeed, direct.q, direct.r, attitude]
        assert self.position_ekf is not None
        if self._previous_position_input is not None:
            self.position_ekf.predict(self._previous_position_input, dt)
            self.position_ekf.update_wind(position_input)
            if readings.gps.sample_time > self._gps_time:
                self.position_ekf.update_gps(self._gps_vector(readings), position_input)
                self._gps_time = readings.gps.sample_time

        self._previous_attitude_input = attitude_input
        self._previous_position_input = position_input
        pn, pe, groundspeed, course, _, _, yaw = self.position_ekf.ekf.x
        return replace(
            direct,
            roll=attitude[0],
            pitch=attitude[1],
            yaw=wrap_angle_2pi(yaw),
            pn=pn,
            pe=pe,
            groundspeed=groundspeed,
            course_angle=wrap_angle_2pi(course),
        )

    @staticmethod
    def _gps_vector(readings: StandardSensorReadings) -> np.ndarray:
        """Extract horizontal GPS position, ground speed and course in radians."""
        gps = readings.gps.data[[0, 1, 3, 4]].copy()
        gps[3] = np.deg2rad(gps[3])
        return gps
