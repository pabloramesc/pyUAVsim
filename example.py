"""Run a fixed-wing waypoint mission with configurable components."""

from pathlib import Path

from pyuavsim import FixedWing, Simulator, WaypointMission
from pyuavsim.actuators import ActuatorSystem, BrushlessMotor, Servo
from pyuavsim.environment import Environment
from pyuavsim.estimation import FullStateEKF
from pyuavsim.sensors.sensor_system import StandardSensorSystem


vehicle = FixedWing(model="aerosonde", airspeed=25.0)
mission = WaypointMission.from_file(Path(__file__).parent / "config/go_waypoint.wp")

sim = Simulator(
    vehicle=vehicle,
    command_source=mission,
    sensors=StandardSensorSystem(),
    estimator=FullStateEKF(),
    actuators=ActuatorSystem(
        aileron=Servo(),
        elevator=Servo(),
        rudder=Servo(),
        motor=BrushlessMotor(vehicle.params),
    ),
    environment=Environment(
        atmosphere="isa",
        wind_model="dryden",
    ),
    dt=0.01,
    warmup=5.0,
)

sim.run(duration=60, realtime=True, render=True)
