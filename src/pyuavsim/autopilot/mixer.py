"""Map controller effort to physical actuator commands."""

from pyuavsim.aircraft.actuator_commands import ActuatorCommands


class FixedWingMixer:
    """Direct mixing for a conventional fixed-wing aircraft."""

    def mix(
        self, roll: float, pitch: float, yaw: float, throttle: float
    ) -> ActuatorCommands:
        return ActuatorCommands(
            aileron=roll, elevator=pitch, rudder=yaw, throttle=throttle
        )
