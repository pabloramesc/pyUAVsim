"""Assemble simulation components and execute the closed-loop simulation."""

import math
import time

from pyuavsim.actuators import ActuatorSystem
from pyuavsim.aircraft import AircraftState
from pyuavsim.autopilot import AutopilotStatus, FlightCommand, MissionControl
from pyuavsim.commands import WaypointMission
from pyuavsim.utils.simulation_clock import SimulationClock
from pyuavsim.utils.simulation_data import SimulationData
from pyuavsim.vehicles import FixedWing


class Simulator:
    """Run a vehicle mission using default or explicitly supplied components.

    Supplied components should be ready to run. During warmup, the aircraft
    applies trim commands while the estimator and guidance are updated.
    """

    def __init__(
        self,
        vehicle: FixedWing,
        command_source: WaypointMission,
        *,
        environment=None,
        dynamics=None,
        sensors=None,
        estimator=None,
        guidance=None,
        controller=None,
        actuators=None,
        dt: float = 0.01,
        warmup: float = 5.0,
    ) -> None:
        self.clock = SimulationClock(dt)
        if not 0.0 <= warmup < float("inf"):
            raise ValueError("warmup must be finite and nonnegative.")
        self.vehicle = vehicle
        self.command_source = command_source
        self.warmup = warmup
        self.environment = (
            environment if environment is not None else vehicle.create_environment()
        )
        self.dynamics = dynamics if dynamics is not None else vehicle.create_dynamics()
        self.sensors = sensors if sensors is not None else vehicle.create_sensors()
        self.estimator = estimator if estimator is not None else vehicle.create_estimator()
        self.actuators = actuators if actuators is not None else vehicle.create_actuators()

        self.state, self.trim_control = vehicle.trim(self.dynamics, self.environment)
        if isinstance(self.actuators, ActuatorSystem):
            self.actuator_state = self.actuators.initialize(self.state, self.trim_control)
        else:
            self.actuator_state = self.trim_control
        if guidance is None or controller is None:
            config = vehicle.create_control_config(self.state, self.trim_control)
            if guidance is None:
                guidance = vehicle.create_guidance(command_source, config)
            if controller is None:
                controller = vehicle.create_controller(config, self.state, self.trim_control)
        self.guidance = guidance
        self.controller = controller
        self.estimated_state = None
        self.control = self.trim_control
        self.status = None

    @property
    def dt(self) -> float:
        return self.clock.dt

    def step(self) -> AircraftState:
        """Advance the simulation by one timestep and return the new physical state."""
        measurements = self.sensors.update(self.state, self.dt)
        self.estimated_state = self.estimator.update(measurements, self.dt)
        command = self.guidance.update(self.estimated_state, self.dt)
        if self.clock.step * self.dt < self.warmup:
            self.control = self.trim_control
            trim_command = FlightCommand(actuators=self.control)
            self.status = AutopilotStatus.from_command(
                self.estimated_state, trim_command, mode="direct"
            )
        else:
            self.control, self.status = self.controller.update(
                self.estimated_state, command, self.dt
            )

        conditions = self.environment.update(self.state, self.dt)
        if isinstance(self.actuators, ActuatorSystem):
            self.actuator_state = self.actuators.update(
                self.control, self.dt, state=self.state, env=conditions
            )
        else:
            self.actuator_state = self.actuators.update(self.control, self.dt)
        self.state = self.dynamics.update(self.state, self.actuator_state, self.dt, conditions)
        self.clock.tick()
        return self.state

    def run(
        self,
        duration: float | None = None,
        *,
        realtime: bool = False,
        render: bool = False,
    ) -> AircraftState:
        """Run for a duration in seconds (rounded up to a full timestep), or until stopped."""
        if duration is not None and not 0.0 <= duration < float("inf"):
            raise ValueError("duration must be finite and nonnegative.")
        steps = None if duration is None else math.ceil(duration / self.dt)
        start_step = self.clock.step
        gui = cli = None
        if render:
            from matplotlib import pyplot as plt
            from pyuavsim.cli import SimConsole
            from pyuavsim.gui import AttitudePositionPanel

            gui = AttitudePositionPanel(use_blit=False, pos_3d=True)
            if isinstance(self.guidance, MissionControl):
                cli = SimConsole()
        render_interval = max(1, round(0.1 / self.dt))
        start_real = time.monotonic()

        try:
            while steps is None or self.clock.step - start_step < steps:
                if gui is not None and not plt.fignum_exists(gui.fig.number):
                    break
                self.step()
                elapsed_steps = self.clock.step - start_step
                if gui is not None:
                    gui.add_data(state=self.state)
                    if elapsed_steps % render_interval == 0 or elapsed_steps == steps:
                        if cli is not None:
                            cli.update(SimulationData(
                                sim_dt=self.dt,
                                sim_time=self.clock.time,
                                sim_step=self.clock.step,
                                uav_state=self.state,
                                control_deltas=self.control,
                                autopilot_status=self.status,
                                mission_control=self.guidance,
                            ))
                        gui.update(state=self.state, pause=0.001)
                if realtime:
                    delay = elapsed_steps * self.dt - (time.monotonic() - start_real)
                    if delay > 0.0:
                        time.sleep(delay)
        except KeyboardInterrupt:
            pass
        finally:
            if cli is not None:
                cli.live.stop()
            if gui is not None:
                plt.close(gui.fig)
        return self.state
