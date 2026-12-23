"""Run a complete UAV mission simulation with live visualization."""

from pyuavsim.actuators import ActuatorSystem
from pyuavsim.aircraft import (
    AircraftDynamics,
    load_airframe_parameters_from_yaml,
)
from pyuavsim.autopilot import Autopilot, AutopilotConfig
from pyuavsim.autopilot.mission_control import MissionControl
from pyuavsim.autopilot.waypoints import load_waypoints_from_txt
from pyuavsim.cli import SimConsole
from pyuavsim.estimation import ModelInversionFilter
from pyuavsim.gui import AttitudePositionPanel
from pyuavsim.sensors.sensor_system import StandardSensorSystem
from pyuavsim.utils.simulation_clock import SimulationClock
from pyuavsim.utils.simulation_data import SimulationData

# Simulation settings
airspeed = 25.0

# Load configuration
params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
waypoints = load_waypoints_from_txt("config/go_waypoint.wp")

# Aircraft and trim
aircraft = AircraftDynamics(params, use_quat=True)
true_state, trim_control = aircraft.trim(Va=airspeed)

# Autopilot configuration
config = AutopilotConfig()
config.calculate_control_gains(params, true_state, trim_control)

# Subsystems
sensors = StandardSensorSystem()
estimator = ModelInversionFilter()
mission = MissionControl(config)
mission.initialize(waypoints, airspeed)
controller = Autopilot(config, initial_control=trim_control)
actuators = ActuatorSystem()

# Display
cli = SimConsole()
gui = AttitudePositionPanel(use_blit=False, pos_3d=True)

# Simulation loop
clock = SimulationClock(dt=0.01)
while True:
    # Estimate state and compute controls
    measurements = sensors.update(true_state, clock.dt)
    estimated_state = estimator.update(measurements, clock.dt)
    flight_cmd = mission.update(true_state, clock.dt)  # TODO: use estimated state
    control = controller.update(true_state, flight_cmd, clock.dt)  # TODO: use estimated state

    # Apply controls and advance the aircraft
    effective_control = actuators.update(control, clock.dt)
    true_state = aircraft.update(true_state, effective_control, clock.dt)

    clock.tick()

    # Update the display
    gui.add_data(state=true_state)

    if clock.time > clock.elapsed_real:
        cli.update(
            SimulationData(
                sim_dt=clock.dt,
                sim_time=clock.time,
                sim_step=clock.step,
                uav_state=true_state,
                control_deltas=controller.control_deltas,
                autopilot_status=controller.status,
                mission_control=mission,
            )
        )
        gui.update(state=true_state, pause=0.01)
