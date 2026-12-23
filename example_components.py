"""Run a complete UAV mission simulation with live visualization."""

from pyuavsim.actuators import ActuatorSystem, BrushlessMotor, Servo
from pyuavsim.aircraft import (
    AircraftDynamics,
    load_airframe_parameters_from_yaml,
)
from pyuavsim.autopilot import Autopilot, AutopilotConfig, FlightCommand
from pyuavsim.autopilot.mission_control import MissionControl
from pyuavsim.autopilot.waypoints import load_waypoints_from_txt
from pyuavsim.cli import SimConsole
from pyuavsim.environment import Environment
from pyuavsim.estimation import FullStateEKF
from pyuavsim.gui import AttitudePositionPanel
from pyuavsim.sensors.sensor_system import StandardSensorSystem
from pyuavsim.utils.simulation_clock import SimulationClock
from pyuavsim.utils.simulation_data import SimulationData

# Simulation settings
airspeed = 25.0
ekf_warmup = 5.0

# Load configuration
params = load_airframe_parameters_from_yaml("config/aerosonde_parameters.yaml")
waypoints = load_waypoints_from_txt("config/go_waypoint.wp")

# Aircraft and trim
environment = Environment(atmosphere="isa", wind_model="dryden")
aircraft = AircraftDynamics(params, use_quat=True)
true_state, trim_control = aircraft.trim(
    Va=airspeed, atmosphere=environment.atmosphere.sample(0.0)
)

# Autopilot configuration
config = AutopilotConfig()
config.BW_course = 40.0
config.calculate_control_gains(params, true_state, trim_control)

# Subsystems
sensors = StandardSensorSystem()
estimator = FullStateEKF()
mission = MissionControl(config)
mission.initialize(waypoints, airspeed)
controller = Autopilot(config, mode="direct")
controller.initialize(true_state, trim_control)
actuators = ActuatorSystem(
    aileron=Servo(), elevator=Servo(), rudder=Servo(), motor=BrushlessMotor(params)
)
actuators.initialize(true_state, trim_control)

# Display
cli = SimConsole()
gui = AttitudePositionPanel(use_blit=False, pos_3d=True)

# Simulation loop
clock = SimulationClock(dt=0.01)
while True:
    # Estimate state and compute controls
    measurements = sensors.update(true_state, clock.dt)
    estimated_state = estimator.update(measurements, clock.dt)
    flight_cmd = mission.update(estimated_state, clock.dt)
    if clock.time < ekf_warmup:
        flight_cmd = FlightCommand(actuators=trim_control)
    else:
        controller.set_mode("navigation")
    control, status = controller.update(estimated_state, flight_cmd, clock.dt)

    # Apply controls and advance the aircraft
    conditions = environment.update(true_state, clock.dt)
    effective_control = actuators.update(
        control, clock.dt, state=true_state, env=conditions
    )
    true_state = aircraft.update(true_state, effective_control, clock.dt, conditions)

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
                control_deltas=control,
                autopilot_status=status,
                mission_control=mission,
            )
        )
        gui.update(state=true_state, pause=0.01)
