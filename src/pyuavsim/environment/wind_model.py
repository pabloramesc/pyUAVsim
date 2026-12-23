"""Generate constant wind and Dryden translational turbulence."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from pyuavsim.aircraft.aircraft_state import AircraftState


class ConstantWindModel:
    """Fixed wind in NED coordinates, in m/s."""

    def __init__(self, wind: ArrayLike = (0.0, 0.0, 0.0)) -> None:
        self.wind = np.array(wind, dtype=float, copy=True)
        if self.wind.shape != (3,) or not np.isfinite(self.wind).all():
            raise ValueError("Wind must contain three finite NED components.")

    def update(self, state: "AircraftState", dt: float) -> np.ndarray:
        return self.wind.copy()


class DrydenWindModel:
    """Steady NED wind plus three Dryden gust components in body coordinates.

    Length scales are in meters and intensities are RMS gust speeds in m/s.
    The default parameters are illustrative fixed turbulence conditions.
    Filter states are advanced in the normalized time Va * dt / L, so they
    can accommodate varying airspeed and timestep without reinitialization.
    """

    def __init__(
        self,
        steady_wind: ArrayLike = (0.0, 0.0, 0.0),
        length_scales: ArrayLike = (200.0, 200.0, 50.0),
        intensities: ArrayLike = (1.0, 1.0, 0.7),
        seed: int | None = None,
    ) -> None:
        self.steady_wind = ConstantWindModel(steady_wind).wind
        self.length_scales = np.array(length_scales, dtype=float, copy=True)
        self.intensities = np.array(intensities, dtype=float, copy=True)
        if self.length_scales.shape != (3,) or not (
            np.isfinite(self.length_scales) & (self.length_scales > 0.0)
        ).all():
            raise ValueError("Length scales must contain three positive finite values.")
        if self.intensities.shape != (3,) or not (
            np.isfinite(self.intensities) & (self.intensities >= 0.0)
        ).all():
            raise ValueError("Intensities must contain three nonnegative finite values.")
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        """Clear the gust filter states."""
        self._longitudinal = 0.0
        self._transverse = np.zeros((2, 2))

    def update(self, state: "AircraftState", dt: float) -> np.ndarray:
        """Advance the filters and return total NED wind in m/s."""
        if not 0.0 <= dt < float("inf"):
            raise ValueError("dt must be finite and nonnegative.")
        time_steps = state.airspeed * dt / self.length_scales
        if dt > 0.0:
            # Exact discrete first-order filter with unit stationary variance.
            step = time_steps[0]
            self._longitudinal = (
                np.exp(-step) * self._longitudinal
                + np.sqrt(-np.expm1(-2.0 * step)) * self.rng.normal()
            )
            # Second-order filters with A = [[0, 1], [-1, -2]], B = [0, 1].
            # Their stationary state covariance is I/4. Use Q = P - F P F.T
            # to sample the exact discrete process noise.
            for i, step in enumerate(time_steps[1:]):
                transition = np.exp(-step) * np.array([
                    [1.0 + step, step],
                    [-step, 1.0 - step],
                ])
                covariance = (np.eye(2) - transition @ transition.T) / 4.0
                noise = self.rng.multivariate_normal(np.zeros(2), covariance)
                self._transverse[i] = transition @ self._transverse[i] + noise

        gust = np.r_[self._longitudinal, self._transverse @ [1.0, np.sqrt(3.0)]]
        return self.steady_wind + state.R_vb.T @ (self.intensities * gust)
