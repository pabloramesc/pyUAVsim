"""Combine atmospheric and wind models into sampled environmental conditions."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from pyuavsim.environment.atmosphere import (
    AtmosphericConditions,
    ConstantAtmosphere,
    ISAAtmosphere,
)
from pyuavsim.environment.wind_model import ConstantWindModel, DrydenWindModel

if TYPE_CHECKING:
    from pyuavsim.aircraft.aircraft_state import AircraftState


@dataclass(frozen=True, eq=False)
class EnvironmentConditions:
    """Snapshot of atmospheric conditions and NED wind in m/s."""

    atmosphere: AtmosphericConditions = field(default_factory=AtmosphericConditions)
    wind: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self) -> None:
        wind = np.array(self.wind, dtype=float, copy=True)
        if wind.shape != (3,) or not np.isfinite(wind).all():
            raise ValueError("Wind must contain three finite NED components (shape (3,)).")
        wind.flags.writeable = False
        object.__setattr__(self, "wind", wind)


class Environment:
    """Sample a selected atmosphere and wind model once per simulation step."""

    def __init__(
        self,
        atmosphere: str | ConstantAtmosphere | ISAAtmosphere = "constant",
        wind_model: str | ConstantWindModel | DrydenWindModel = "constant",
    ) -> None:
        if isinstance(atmosphere, str):
            models = {"constant": ConstantAtmosphere, "isa": ISAAtmosphere}
            if atmosphere not in models:
                raise ValueError(f"Unknown atmosphere model: {atmosphere}")
            atmosphere = models[atmosphere]()
        if isinstance(wind_model, str):
            models = {"constant": ConstantWindModel, "dryden": DrydenWindModel}
            if wind_model not in models:
                raise ValueError(f"Unknown wind model: {wind_model}")
            wind_model = models[wind_model]()
        self.atmosphere = atmosphere
        self.wind_model = wind_model

    def update(self, state: "AircraftState", dt: float) -> EnvironmentConditions:
        """Return local conditions, advancing the wind model by dt seconds."""
        if not 0.0 <= dt < float("inf"):
            raise ValueError("dt must be finite and nonnegative.")
        atmosphere = self.atmosphere.sample(state.altitude)
        return EnvironmentConditions(atmosphere, self.wind_model.update(state, dt))
