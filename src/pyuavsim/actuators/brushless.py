"""Brushless motor and propeller rotational dynamics."""

import math

from scipy.integrate import solve_ivp

from pyuavsim.aircraft.airframe_parameters import AirframeParameters
from pyuavsim.aircraft.propulsion_model import PropulsionModel


class BrushlessMotor:
    """Propeller shaft dynamics with quasi-steady motor current and fixed battery voltage."""

    def __init__(self, params: AirframeParameters, inertia: float = 0.0015) -> None:
        # APC 20x10E propeller inertia is 0.001131 kg m²; the total includes
        # an estimated contribution from the AXI 5345/20 rotating assembly.
        # https://www.apcprop.com/propeller-technical-data-files/20x10E-PERF.PE0
        if not 0.0 < inertia < math.inf:
            raise ValueError("inertia must be finite and positive.")
        positive_params = (
            params.Vmax, params.KV, params.KQ, params.Rmotor, params.Dprop, params.CQ0
        )
        if not all(0.0 < value < math.inf for value in positive_params):
            raise ValueError("Motor and propeller parameters must be finite and positive.")
        self.params = params
        self.inertia = inertia
        self.propulsion = PropulsionModel(params)
        self.reset()

    def reset(self, speed: float = 0.0) -> None:
        """Set the motor shaft speed in rad/s."""
        if not 0.0 <= speed < math.inf:
            raise ValueError("Motor speed must be finite and nonnegative.")
        self.speed = speed

    def initialize(self, throttle: float, airspeed: float, rho: float) -> None:
        """Initialize at the steady-state speed for the current flight condition."""
        voltage = self._voltage(throttle, airspeed, rho)
        self.reset(max(0.0, self.propulsion.propeller_speed(voltage, airspeed, rho)))

    def update(self, throttle: float, dt: float, *, airspeed: float, rho: float) -> float:
        """Advance shaft speed under the applied voltage and aerodynamic load."""
        if not 0.0 < dt < math.inf:
            raise ValueError("dt must be finite and positive.")
        voltage = self._voltage(throttle, airspeed, rho)

        def derivative(t, y):
            speed = max(0.0, y[0])
            current = (voltage - self.params.KV * speed) / self.params.Rmotor
            motor_torque = self.params.KQ * (current - self.params.i0)
            load_torque = self.propulsion.torque_from_speed(speed, airspeed, rho)
            acceleration = (motor_torque - load_torque) / self.inertia
            if speed == 0.0:
                acceleration = max(0.0, acceleration)
            return [acceleration]

        result = solve_ivp(derivative, (0.0, dt), [self.speed], rtol=1e-6, atol=1e-6)
        if not result.success:
            raise RuntimeError(f"Motor integration failed: {result.message}")
        self.speed = max(0.0, float(result.y[0, -1]))
        return self.speed

    def _voltage(self, throttle: float, airspeed: float, rho: float) -> float:
        if not math.isfinite(throttle):
            raise ValueError("Throttle must be finite.")
        if not 0.0 <= airspeed < math.inf or not 0.0 < rho < math.inf:
            raise ValueError("Airspeed and density must be finite and physically valid.")
        return self.params.Vmax * min(max(throttle, 0.0), 1.0)
