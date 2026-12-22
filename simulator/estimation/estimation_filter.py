from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from simulator.math.kinematics import euler_kinematics
from simulator.sensors.sensor_reading import StandardSensorReadings
from simulator.utils.types import FloatLike


@dataclass
class EstimatedState:
    """Flight variables estimated from the available sensor measurements."""

    roll: FloatLike
    pitch: FloatLike
    yaw: FloatLike
    p: FloatLike
    q: FloatLike
    r: FloatLike
    airspeed: FloatLike
    altitude: FloatLike  # Barometric altitude estimate (m)
    pn: FloatLike
    pe: FloatLike
    pd: FloatLike
    groundspeed: FloatLike  # Horizontal ground speed (m/s)
    course_angle: FloatLike

    @property
    def ned_position(self) -> NDArray[np.floating]:
        return np.array([self.pn, self.pe, self.pd], dtype=float)

    @property
    def attitude_angles(self) -> NDArray[np.floating]:
        return np.array([self.roll, self.pitch, self.yaw], dtype=float)

    @property
    def angular_rates(self) -> NDArray[np.floating]:
        return np.array([self.p, self.q, self.r], dtype=float)

    @property
    def yaw_rate(self) -> float:
        """Euler yaw angle rate in radians per second."""
        return (euler_kinematics(self.attitude_angles) @ self.angular_rates)[2].item()

    def as_array(self) -> NDArray[np.floating]:
        return np.array(
            [
                self.roll,
                self.pitch,
                self.yaw,
                self.p,
                self.q,
                self.r,
                self.airspeed,
                self.altitude,
                self.pn,
                self.pe,
                self.pd,
                self.groundspeed,
                self.course_angle,
            ],
            dtype=float,
        )


class EstimationFilter(ABC):
    @abstractmethod
    def reset(self) -> None:
        """Clear the estimator state."""

    @abstractmethod
    def update(self, readings: StandardSensorReadings, dt: float) -> EstimatedState:
        """Estimate the aircraft state from the available sensor readings."""
