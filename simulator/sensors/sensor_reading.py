from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SensorReading:
    """A measurement with sampling timestamp and freshness information."""

    time: float
    data: np.ndarray
    is_new: bool = True
    sensor_name: str | None = None
    sensor_id: int | None = None
    reading_names: list[str] | None = None
    reading_units: list[str] | None = None


@dataclass
class SensorReadings:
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
