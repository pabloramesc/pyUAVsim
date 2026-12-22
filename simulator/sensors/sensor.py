"""
Copyright (c) 2022 Pablo Ramirez Escudero

This software is released under the MIT License.
https://opensource.org/licenses/MIT
"""

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from math import floor, isfinite

import numpy as np

from simulator.aircraft import AircraftState
from simulator.sensors.sensor_reading import SensorReading


@dataclass
class SensorParams(ABC):
    """
    General sensor configuration handler

    Attributes
    ----------
    sample_rate : float
        Sensor sampling rate in Hz

    reading_delay : float
        Sensor processing delay between sampling and reading available
    """

    sample_rate: float
    reading_delay: float


class Sensor(ABC):
    _count = 0

    def __init__(
        self,
        params: SensorParams,
        name: str | None = None,
        reading_names: list[str] | None = None,
        reading_units: list[str] | None = None,
    ) -> None:
        """General sensor class initialization.

        Parameters
        ----------
        params : SensorParams
            Parameters of the sensor
        name : str, optional
            Name of the sensor, by default None
        reading_names : list[str], optional
            Names of each reading provided by the sensor, by default None
        reading_units : list[str], optional
            Units of each reading provided by the sensor, by default None
        """
        if not isfinite(params.sample_rate) or params.sample_rate <= 0.0:
            raise ValueError("Sensor sample rate must be finite and positive.")
        if not isfinite(params.reading_delay) or params.reading_delay < 0.0:
            raise ValueError("Sensor reading delay must be finite and nonnegative.")

        self.sample_rate = params.sample_rate
        self.sample_period = 1.0 / params.sample_rate
        self.reading_delay = params.reading_delay

        Sensor._count += 1
        self.id = Sensor._count

        self.name = name if name is not None else f"{type(self).__name__}_{self.id}"
        self.reading_names = reading_names
        self.reading_units = reading_units

        self.last_update_time = 0.0
        self.ideal_value: np.ndarray | None = None
        self.noisy_value: np.ndarray | None = None

        self._next_sample_time = 0.0
        self._pending_readings: deque[tuple[float, np.ndarray]] = deque()
        self._available_reading: tuple[float, np.ndarray] | None = None
        self._last_reading: tuple[float, np.ndarray] | None = None

    def initialize(self, state: AircraftState, t: float) -> None:
        """Initialize the sensor with a measurement available at time t."""
        self.last_update_time = t
        self._next_sample_time = t + self.sample_period
        self.ideal_value = self.get_ideal_value(state, t)
        self.noisy_value = self.get_noisy_value(t)

        self._pending_readings.clear()
        self._available_reading = (t, self.noisy_value)
        self._last_reading = None

    def needs_update(self, t: float) -> bool:
        """Check whether the next scheduled sampling time has been reached."""
        return t + 1e-9 >= self._next_sample_time

    def update(self, state: AircraftState, t: float, force: bool = False) -> bool:
        """Sample the supplied state if a measurement is due."""
        if self._available_reading is None:
            raise ValueError("Sensor must be initialized before update.")
        if not self.needs_update(t) and not force:
            return False

        self.last_update_time = t
        self.ideal_value = self.get_ideal_value(state, t)
        self.noisy_value = self.get_noisy_value(t)
        self._pending_readings.append((t, self.noisy_value))

        # Keep the sampling schedule independent of simulation step rounding.
        if self.needs_update(t):
            periods = floor((t + 1e-9 - self._next_sample_time) / self.sample_period) + 1
            self._next_sample_time += periods * self.sample_period

        return True

    @abstractmethod
    def get_ideal_value(self, state: AircraftState, t: float) -> np.ndarray:
        """Interface method to implement the sensor measurement model.
        The `ideal_value` is the ideal measurement calculated from the aircraft's state without noise.
        """

    @abstractmethod
    def get_noisy_value(self, t: float) -> np.ndarray:
        """Interface method to implement the sensor noise model.
        The `noisy_value` is the real measurement with noise and digitalization.
        """

    def _get_available_reading(self, t: float) -> tuple[float, np.ndarray]:
        if self._available_reading is None:
            raise ValueError("Sensor must be initialized before reading.")

        while self._pending_readings:
            sample_time, _ = self._pending_readings[0]
            if sample_time + self.reading_delay > t + 1e-9:
                break
            self._available_reading = self._pending_readings.popleft()

        return self._available_reading

    def read(self, t: float) -> SensorReading:
        """Return the latest available measurement at time t.

        A measurement is new only on its first read after becoming available.
        The timestamp is the actual sampling time, including for delayed data.
        """
        reading = self._get_available_reading(t)
        data_time, data_value = reading
        is_new = reading is not self._last_reading
        self._last_reading = reading

        return SensorReading(
            time=data_time,
            data=data_value,
            is_new=is_new,
            sensor_name=self.name,
            sensor_id=self.id,
            reading_names=self.reading_names,
            reading_units=self.reading_units,
        )

    def get_data_time(self, t: float) -> float:
        """Return the timestamp of the available measurement without consuming it."""
        return self._get_available_reading(t)[0]
