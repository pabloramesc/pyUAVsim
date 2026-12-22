from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SensorReading:
    """Ideal and noisy data from the same sample, with delivery timestamps."""

    sample_time: float
    delivery_time: float
    data: np.ndarray
    ideal_data: np.ndarray
    is_new: bool = True


@dataclass
class StandardSensorReadings:
    accel: SensorReading
    gyro: SensorReading
    baro: SensorReading
    airspeed: SensorReading
    compass: SensorReading
    gps: SensorReading

    def as_array(self) -> np.ndarray:
        return np.hstack(
            [
                self.accel.data,
                self.gyro.data,
                self.baro.data,
                self.airspeed.data,
                self.compass.data,
                self.gps.data,
            ]
        )
