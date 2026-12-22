from dataclasses import dataclass, field

import numpy as np

from simulator.aircraft.aircraft_state import AircraftState
from simulator.sensors.sensor import Sensor, SensorParams
from simulator.math.angles import wrap_angle_2pi


@dataclass
class GPSParams(SensorParams):
    """
    GPS configuration handler, children of `SensorParams`

    Attributes
    ----------
    sample_rate : float
        Sampling rate of the GPS sensor in Hz.
    reading_delay : float
        Delay in seconds before a GPS reading is available.
    position_std : np.ndarray
        Standard deviation of position noise in meters (3-element array for
        north, east, down).
    velocity_std : np.ndarray
        Standard deviation of velocity noise in m/s (3-element array for
        north, east, down).
    time_constant : float
        Time constant for the first-order Gauss-Markov process modeling
        GPS position error, in seconds.
    """

    sample_rate: float = 1.0  # Hz
    reading_delay: float = 0.0  # seconds
    position_std: np.ndarray = field(
        default_factory=lambda: np.array([0.21, 0.21, 0.40])
    )  # meters
    velocity_std: np.ndarray = field(
        default_factory=lambda: np.array([0.05, 0.05, 0.05])
    )  # m/s
    time_constant: float = 1100.0  # seconds


class GPS(Sensor):
    params: GPSParams

    def __init__(
        self, params: GPSParams, name: str = "gps"
    ) -> None:
        super().__init__(
            params,
            name=name,
            reading_names=["pn", "pe", "pd", "Vg", "chi"],
            reading_units=["m", "m", "m", "m/s", "deg"],
        )

        self.position_error = np.zeros(3)

    def reset(self) -> None:
        super().reset()
        self.position_error = np.zeros(3)

    def measure(
        self, state: AircraftState, t: float
    ) -> tuple[np.ndarray, np.ndarray]:
        # Update position error using first-order Gauss-Markov process
        self.position_error = np.exp(
            -self.params.sample_rate / self.params.time_constant
        ) * self.position_error + np.random.normal(
            0.0, self.params.position_std, size=3
        )
        position_ideal = state.ned_position
        position_noisy = position_ideal + self.position_error

        # Calculate velocity uncertainty
        vn, ve, vd = state.ned_velocity
        Vg = np.sqrt(vn**2 + ve**2)
        heading = np.arctan2(ve, vn)

        sigma_vn, sigma_ve, sigma_vd = self.params.velocity_std
        # sigma_Vg = np.sqrt(
        #     (vn**2 * sigma_vn**2 + ve**2 * sigma_ve**2) / (vn**2 + ve**2)
        # )
        # sigma_chi = np.sqrt(
        #     (ve**2 * sigma_vn**2 + vn**2 * sigma_ve**2) / (vn**2 + ve**2)**2
        # )

        # Simplified expressions for sigma_vn = sigma_ve
        sigma_Vg = sigma_vn
        sigma_chi = sigma_vn / Vg

        Vg_noisy = Vg + np.random.normal(0.0, sigma_Vg)
        heading_noisy = heading + np.random.normal(0.0, sigma_chi)

        ideal_value = np.array(
            [
                position_ideal[0],
                position_ideal[1],
                -position_ideal[2],
                Vg,
                np.rad2deg(wrap_angle_2pi(heading)),
            ]
        )
        noisy_value = np.array(
            [
                position_noisy[0],
                position_noisy[1],
                -position_noisy[2],
                Vg_noisy,
                np.rad2deg(wrap_angle_2pi(heading_noisy)),
            ]
        )
        return ideal_value, noisy_value
