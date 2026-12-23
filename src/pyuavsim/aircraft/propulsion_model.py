"""Compute propeller thrust and torque."""

import numpy as np

from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.aircraft.airframe_parameters import AirframeParameters
from pyuavsim.aircraft.actuator_commands import ActuatorCommands


class PropulsionModel:
    def __init__(self, params: AirframeParameters) -> None:
        """Initialize the ForcesMoments class.

        Args:
            params: Instance of AirframeParameters containing the aircraft's properties
        """
        self.params = params

    def calculate_forces_moments(
        self, state: AircraftState, deltas: ActuatorCommands
    ) -> np.ndarray:
        """Calcuate propulsion forces and moments acting on the aircraft.

        Args:
            state: Current aircraft's state
            deltas: Current cotrol deltas

        Returns:
            Calculated external forces and moments array in body frame: [fx, fy, fx, l,
            m, n]
        """
        Vin = self.params.Vmax * deltas.throttle

        # propulsion forces in body frame
        T_prop = self.propulsion_force(Vin, state.airspeed, state.rho)

        # propulsion moments
        Q_prop = self.propulsion_moment(Vin, state.airspeed, state.rho)

        # total forces and moments
        u = np.zeros(6)
        u[0:3] = np.array([T_prop, 0.0, 0.0])
        u[3:6] = np.array([-Q_prop, 0.0, 0.0])
        return u

    def propeller_speed(self, Vin: float, Va: float, rho: float | None = None) -> float:
        """Calculate the propeller speed using the DC motor model.

        Args:
            Vin: Motor voltage in V
            Va: Aircraft's current airspeed in m/s.
            rho: Air density in kg/m³, defaulting to the airframe parameter.

        Returns:
            The propeller speed in radians per second (rad/s)
        """
        rho = self.params.rho if rho is None else rho
        a = (
            rho * self.params.Dprop**5 / (2.0 * np.pi) ** 2 * self.params.CQ0
        )  # a = (rho D^5 / (2 pi)^2) CQ0
        b = (
            rho * self.params.Dprop**4 / (2.0 * np.pi) * self.params.CQ1 * Va
            + self.params.KQ * self.params.KV / self.params.Rmotor
        )  # b = (rho D^4 / (2 pi)) CQ1 Va + (KQ KV / R)
        c = (
            rho * self.params.Dprop**3 * self.params.CQ2 * Va**2
            - self.params.KQ / self.params.Rmotor * Vin
            + self.params.KQ * self.params.i0
        )  # c = (rho D^3) Cq2 Va^2 - (KQ / R) Vin + KQ i0
        Omega = (-b + np.sqrt(b**2 - 4 * a * c)) / (2.0 * a)
        return Omega

    def propulsion_force(self, Vin: float, Va: float, rho: float | None = None) -> float:
        """Calculate the motor force acting on the aircraft.

        Args:
            Vin: Motor voltage in V
            Va: Aircraft's current airspeed in m/s.
            rho: Air density in kg/m³, defaulting to the airframe parameter.

        Returns:
            The motor force acting on the aircraft in newtons (N)
        """
        rho = self.params.rho if rho is None else rho
        Omega = self.propeller_speed(Vin, Va, rho)
        Jprop = 2.0 * np.pi * Va / (Omega * self.params.Dprop)  # advance ratio
        CT_vs_J = self.params.CT0 + self.params.CT1 * Jprop + self.params.CT2 * Jprop**2
        Tp = rho * (0.5 * Omega / np.pi) ** 2 * self.params.Dprop**4 * CT_vs_J
        return Tp  # motor thrust

    def propulsion_moment(self, Vin: float, Va: float, rho: float | None = None) -> float:
        """Calculate the motor moment acting on the aircraft.

        Args:
            Vin: Motor voltage in V
            Va: Aircraft's current airspeed in m/s.
            rho: Air density in kg/m³, defaulting to the airframe parameter.

        Returns:
            The motor moment acting on the aircraft in newton-meters (Nm)
        """
        rho = self.params.rho if rho is None else rho
        Omega = self.propeller_speed(Vin, Va, rho)
        Jprop = 2.0 * np.pi * Va / (Omega * self.params.Dprop)  # advance ratio
        CQ_vs_J = self.params.CQ0 + self.params.CQ1 * Jprop + self.params.CQ2 * Jprop**2
        Qp = rho * (0.5 * Omega / np.pi) ** 2 * self.params.Dprop**5 * CQ_vs_J
        return Qp  # motor torque
