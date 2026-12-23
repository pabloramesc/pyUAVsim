"""Compute propeller thrust and torque."""

import numpy as np

from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.aircraft.airframe_parameters import AirframeParameters
from pyuavsim.aircraft.actuator_commands import ActuatorCommands
from pyuavsim.aircraft.actuator_state import ActuatorState


class PropulsionModel:
    def __init__(self, params: AirframeParameters) -> None:
        """Initialize the ForcesMoments class.

        Args:
            params: Instance of AirframeParameters containing the aircraft's properties
        """
        self.params = params

    def calculate_forces_moments(
        self, state: AircraftState, deltas: ActuatorCommands | ActuatorState
    ) -> np.ndarray:
        """Calcuate propulsion forces and moments acting on the aircraft.

        Args:
            state: Current aircraft's state
            deltas: Current cotrol deltas

        Returns:
            Calculated external forces and moments array in body frame: [fx, fy, fx, l,
            m, n]
        """
        speed = deltas.propeller_speed if isinstance(deltas, ActuatorState) else None
        if speed is None:
            voltage = self.params.Vmax * deltas.throttle
            speed = self.propeller_speed(voltage, state.airspeed, state.rho)

        T_prop = self.thrust_from_speed(speed, state.airspeed, state.rho)
        Q_prop = self.torque_from_speed(speed, state.airspeed, state.rho)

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
        speed = self.propeller_speed(Vin, Va, rho)
        return self.thrust_from_speed(speed, Va, rho)

    def propulsion_moment(self, Vin: float, Va: float, rho: float | None = None) -> float:
        """Calculate the motor moment acting on the aircraft.

        Args:
            Vin: Motor voltage in V
            Va: Aircraft's current airspeed in m/s.
            rho: Air density in kg/m³, defaulting to the airframe parameter.

        Returns:
            The motor moment acting on the aircraft in newton-meters (Nm)
        """
        speed = self.propeller_speed(Vin, Va, rho)
        return self.torque_from_speed(speed, Va, rho)

    def thrust_from_speed(self, speed: float, Va: float, rho: float | None = None) -> float:
        """Calculate thrust in N from the actual shaft speed in rad/s."""
        rho = self.params.rho if rho is None else rho
        n = speed / (2.0 * np.pi)
        advance = Va / self.params.Dprop
        # Expanded advance-ratio polynomial remains finite at zero shaft speed.
        return rho * self.params.Dprop**4 * (
            self.params.CT0 * n**2 + self.params.CT1 * n * advance
            + self.params.CT2 * advance**2
        )

    def torque_from_speed(self, speed: float, Va: float, rho: float | None = None) -> float:
        """Calculate aerodynamic load torque in Nm from shaft speed in rad/s."""
        rho = self.params.rho if rho is None else rho
        n = speed / (2.0 * np.pi)
        advance = Va / self.params.Dprop
        return rho * self.params.Dprop**5 * (
            self.params.CQ0 * n**2 + self.params.CQ1 * n * advance
            + self.params.CQ2 * advance**2
        )
