import math

import numpy as np
import pytest

from pyuavsim import FixedWing
from pyuavsim.actuators import ActuatorState, ActuatorSystem, BrushlessMotor, Servo
from pyuavsim.aircraft import ActuatorCommands, AircraftState, PropulsionModel
from pyuavsim.environment import Environment


@pytest.fixture
def vehicle():
    return FixedWing()


def test_servo_first_order_response_and_rate_limit():
    servo = Servo(time_constant=0.1, max_rate=1.0, min_position=-0.5, max_position=0.5)
    assert servo.update(0.05, 0.1) == pytest.approx(0.05 * (1.0 - math.exp(-1.0)))

    servo.reset()
    assert servo.update(1.0, 0.2) == pytest.approx(0.2)
    # The servo slews for another 0.2 s, then follows the exponential tail.
    assert servo.update(1.0, 0.3) == pytest.approx(0.5 - 0.1 * math.exp(-1.0))
    assert servo.update(1.0, 2.0) == pytest.approx(0.5)
    assert servo.update(-1.0, 0.1) == pytest.approx(0.4)
    assert servo.update(-1.0, 2.0) == pytest.approx(-0.5, abs=1e-5)


def test_motor_converges_to_steady_state_and_stops(vehicle):
    motor = BrushlessMotor(vehicle.params)
    propulsion = PropulsionModel(vehicle.params)
    airspeed, rho = 25.0, 1.225
    throttle = 0.6
    equilibrium = propulsion.propeller_speed(vehicle.params.Vmax * throttle, airspeed, rho)
    speed = motor.update(throttle, 0.01, airspeed=airspeed, rho=rho)
    assert 0.0 < speed < equilibrium
    assert motor.update(throttle, 0.5, airspeed=airspeed, rho=rho) == pytest.approx(equilibrium, rel=1e-5)

    motor.initialize(0.4, airspeed, rho)
    initial = motor.speed
    assert motor.update(0.4, 0.01, airspeed=airspeed, rho=rho) == pytest.approx(initial)
    assert motor.update(0.0, 0.5, airspeed=0.0, rho=rho) == pytest.approx(0.0, abs=1e-5)
    assert motor.update(0.0, 0.1, airspeed=0.0, rho=rho) == 0.0


def test_actuator_system_preserves_ideal_channels_and_trim(vehicle):
    dynamics = vehicle.create_dynamics()
    state, command = vehicle.trim(dynamics, Environment(atmosphere="isa"))
    ideal = ActuatorSystem().update(command, 0.01)
    np.testing.assert_array_equal(ideal.values, command.values)
    assert ideal is not command

    actuators = vehicle.create_actuators()
    initial = actuators.initialize(state, command)
    assert isinstance(initial, ActuatorState)
    np.testing.assert_allclose(initial.controls.values, command.values)
    np.testing.assert_allclose(dynamics.forces_moments(state, initial), dynamics.forces_moments(state, command))

    changed = ActuatorCommands(aileron=0.5, elevator=command.elevator, rudder=command.rudder, throttle=1.0)
    applied = actuators.update(changed, 0.01, state=state)
    assert command.aileron < applied.aileron < changed.aileron
    assert initial.propeller_speed < applied.propeller_speed
    assert applied.propeller_speed < dynamics.propulsion.propeller_speed(vehicle.params.Vmax, state.airspeed, state.rho)
    np.testing.assert_allclose(initial.controls.values, command.values)

    # The actual shaft speed, rather than the throttle's equilibrium speed,
    # controls the thrust applied to the aircraft.
    forces = dynamics.propulsion.calculate_forces_moments(state, applied)
    assert forces[0] == pytest.approx(dynamics.propulsion.thrust_from_speed(applied.propeller_speed, state.airspeed, state.rho))
    assert forces[0] < dynamics.propulsion.calculate_forces_moments(state, applied.controls)[0]


def test_stationary_propeller_forces_are_finite(vehicle):
    propulsion = PropulsionModel(vehicle.params)
    state = AircraftState()
    stopped = ActuatorState(0.0, 0.0, 0.0, 0.0, propeller_speed=0.0)
    assert np.isfinite(propulsion.calculate_forces_moments(state, stopped)).all()
    assert propulsion.thrust_from_speed(0.0, 0.0) == 0.0
    assert propulsion.torque_from_speed(0.0, 0.0) == 0.0
