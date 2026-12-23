"""Run a complete UAV mission simulation with live visualization."""

import time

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
from pyuavsim.utils.simulation_data import SimulationData

aerosonde_params = load_airframe_parameters_from_yaml(
    file_path=r"config/aerosonde_parameters.yaml"
)

waypoints_file = r"config/go_waypoint.wp"
waypoints_list = load_waypoints_from_txt(waypoints_file)

dt = 0.01

# Aircraft and trim
aircraft = AircraftDynamics(params=aerosonde_params, use_quat=True)
state_trim, control_trim = aircraft.trim(Va=25.0)

# Autopilot configuration
config = AutopilotConfig()
config.calculate_control_gains(
    params=aerosonde_params, state_trim=state_trim, control_trim=control_trim
)

# Subsytems
sensors = StandardSensorSystem()
estimator = ModelInversionFilter()
mission = MissionControl(config, waypoints_list, airspeed=25.0)
controller = Autopilot(config, control_ini=control_trim)
actuators = ActuatorSystem()


cli = SimConsole()
gui = AttitudePositionPanel(use_blit=False, pos_3d=True)

true_state = state_trim

t_sim = 0.0  # simulation time
k_sim = 0  # simulation steps
t0 = time.time()
while True:
    t_sim += dt
    k_sim += 1

    measurements = sensors.update(true_state, dt)
    estimated_state = estimator.update(measurements, dt)
    flight_cmd = mission.update(true_state, dt)  # TODO: use estimated state
    control = controller.update(true_state, flight_cmd, dt)  # TODO: use estimated state

    effective_control = actuators.update(control, dt)
    true_state = aircraft.update(true_state, effective_control, dt)

    gui.add_data(state=true_state)

    t_real = time.time() - t0
    if t_sim > t_real:
        cli.update(
            SimulationData(
                dt_sim=dt,
                t_sim=t_sim,
                k_sim=k_sim,
                uav_state=true_state,
                control_deltas=controller.control_deltas,
                autopilot_status=controller.status,
                mission_control=mission,
            )
        )
        gui.update(state=true_state, pause=0.01)
