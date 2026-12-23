"""Atmospheric conditions and interchangeable atmosphere models."""

from dataclasses import dataclass

from pyuavsim.environment.isa import isa_density, isa_pressure, isa_temperature
from pyuavsim.environment.isa_constants import (
    MSL_STANDARD_DENSITY,
    MSL_STANDARD_PRESSURE,
    MSL_STANDARD_TEMPERTURE,
)


@dataclass(frozen=True)
class AtmosphericConditions:
    """Local air density (kg/m³), absolute pressure (Pa) and temperature (K)."""

    density: float = MSL_STANDARD_DENSITY
    pressure: float = MSL_STANDARD_PRESSURE
    temperature: float = MSL_STANDARD_TEMPERTURE


class ConstantAtmosphere:
    """Fixed atmospheric properties, independent of altitude."""

    def __init__(
        self,
        density: float = MSL_STANDARD_DENSITY,
        pressure: float = MSL_STANDARD_PRESSURE,
        temperature: float = MSL_STANDARD_TEMPERTURE,
    ) -> None:
        self.conditions = AtmosphericConditions(density, pressure, temperature)

    def sample(self, altitude: float) -> AtmosphericConditions:
        return self.conditions


class ISAAtmosphere:
    """International Standard Atmosphere as a function of altitude in meters."""

    def sample(self, altitude: float) -> AtmosphericConditions:
        return AtmosphericConditions(
            density=isa_density(altitude),
            pressure=isa_pressure(altitude),
            temperature=isa_temperature(altitude),
        )
