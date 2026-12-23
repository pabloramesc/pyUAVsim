"""Fixed-wing model configuration and default simulation components."""

from importlib.resources import as_file, files

import numpy as np

from pyuavsim.actuators import ActuatorSystem, BrushlessMotor, Servo
from pyuavsim.aircraft import (
    ActuatorCommands,
    AircraftDynamics,
    AircraftState,
    load_airframe_parameters_from_yaml,
)
from pyuavsim.autopilot import Autopilot, AutopilotConfig, MissionControl
from pyuavsim.commands import WaypointMission
from pyuavsim.environment import Environment
from pyuavsim.estimation import FullStateEKF
from pyuavsim.sensors.sensor_system import StandardSensorSystem


class FixedWing:
    """Configure a fixed-wing aircraft and construct its default components."""

    def __init__(
        self,
        model: str = "aerosonde",
        *,
        airspeed: float = 25.0,
        altitude: float = 0.0,
    ) -> None:
        if model != "aerosonde":
            raise ValueError(f"Unknown fixed-wing model: {model}")
        if not 0.0 < airspeed < float("inf"):
            raise ValueError("airspeed must be finite and positive.")
        if not np.isfinite(altitude):
            raise ValueError("altitude must be finite.")

        self.model = model
        self.airspeed = airspeed
        self.altitude = altitude
        resource = files("pyuavsim.vehicles").joinpath("models", f"{model}.yaml")
        with as_file(resource) as path:
            self.params = load_airframe_parameters_from_yaml(path)

    def create_dynamics(self) -> AircraftDynamics:
        return AircraftDynamics(self.params, use_quat=True)

    def create_environment(self) -> Environment:
        return Environment(atmosphere="isa", wind_model="dryden")

    def create_sensors(self) -> StandardSensorSystem:
        return StandardSensorSystem()

    def create_estimator(self) -> FullStateEKF:
        return FullStateEKF()

    def create_actuators(self) -> ActuatorSystem:
        return ActuatorSystem(
            aileron=Servo(), elevator=Servo(), rudder=Servo(),
            motor=BrushlessMotor(self.params),
        )

    def trim(
        self, dynamics: AircraftDynamics, environment: Environment
    ) -> tuple[AircraftState, ActuatorCommands]:
        """Calculate initial state and actuator commands in steady flight."""
        return dynamics.trim(
            Va=self.airspeed,
            pos_ned=[0.0, 0.0, -self.altitude],
            atmosphere=environment.atmosphere.sample(self.altitude),
            verbose=False,
        )

    def create_control_config(
        self, state: AircraftState, control: ActuatorCommands
    ) -> AutopilotConfig:
        config = AutopilotConfig()
        config.BW_course = 40.0
        config.calculate_control_gains(self.params, state, control)
        return config

    def create_guidance(
        self, mission: WaypointMission, config: AutopilotConfig
    ) -> MissionControl:
        guidance = MissionControl(config)
        guidance.initialize(mission.waypoints, self.airspeed)
        return guidance

    def create_controller(
        self, config: AutopilotConfig, state: AircraftState, control: ActuatorCommands
    ) -> Autopilot:
        controller = Autopilot(config, mode="navigation")
        controller.initialize(state, control)
        return controller
