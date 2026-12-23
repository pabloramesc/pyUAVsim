"""Define flight commands and implement feedback control laws."""


import numpy as np

from pyuavsim.aircraft.actuator_commands import ActuatorCommands
from pyuavsim.aircraft.aircraft_state import AircraftState
from pyuavsim.autopilot.autopilot_config import AutopilotConfig
from pyuavsim.autopilot.pid_controller import PIDController
from pyuavsim.environment.constants import EARTH_GRAVITY_CONSTANT as g
from pyuavsim.math.angles import diff_angle_pi

class FlightControl:

    def __init__(self, config: AutopilotConfig) -> None:
        """Initialize the FlightControl with the given autopilot configuration.

        Args:
            config: Configuration object containing the autopilot settings and control
                parameters.
        """
        self.config = config
        self.trim_control = ActuatorCommands()

        self.pid_course_roll = PIDController(
            kp=self.config.kp_course_roll,
            ki=self.config.ki_course_roll,
            kd=self.config.kd_course_roll,
            max_output=self.config.max_roll,
            min_output=self.config.min_roll,
        )

        self.pid_sideslip_rudder = PIDController(
            kp=self.config.kp_sideslip_rudder,
            ki=self.config.ki_sideslip_rudder,
            kd=self.config.kd_sideslip_rudder,
            max_output=self.config.max_rudder,
            min_output=self.config.min_rudder,
        )

        self.xi_damper = 0.0

        self.pid_turn_coord = PIDController(
            kp=self.config.kp_turn_coord,
            ki=self.config.ki_turn_coord,
            kd=self.config.kd_turn_coord,
            max_output=self.config.max_rudder,
            min_output=self.config.min_rudder,
        )

        self.pid_altitude_pitch = PIDController(
            kp=self.config.kp_altitude_pitch,
            ki=self.config.ki_altitude_pitch,
            kd=self.config.kd_altitude_pitch,
            max_output=self.config.max_pitch,
            min_output=self.config.min_pitch,
        )

        self.pid_airspeed_throttle = PIDController(
            kp=self.config.kp_airspeed_throttle,
            ki=self.config.ki_airspeed_throttle,
            kd=self.config.kd_airspeed_throttle,
            max_output=self.config.max_throttle,
            min_output=self.config.min_throttle,
        )

        self.pid_airspeed_pitch = PIDController(
            kp=self.config.kp_airspeed_pitch,
            ki=self.config.ki_airspeed_pitch,
            kd=self.config.kd_airspeed_pitch,
            max_output=self.config.max_pitch,
            min_output=self.config.min_pitch,
        )

    def initialize(self, trim_state: AircraftState, trim_control: ActuatorCommands) -> None:
        """Set feedforward offsets for steady straight-flight trim."""
        self.trim_control = ActuatorCommands(trim_control.values)
        self.pid_course_roll.bias = trim_state.roll
        self.pid_altitude_pitch.bias = trim_state.pitch
        self.pid_airspeed_throttle.bias = trim_control.throttle
        self.pid_sideslip_rudder.bias = trim_control.rudder
        self.reset()

    def reset(self) -> None:
        """Clear all controller integrators and yaw damper state."""
        for controller in (
            self.pid_course_roll,
            self.pid_sideslip_rudder,
            self.pid_turn_coord,
            self.pid_altitude_pitch,
            self.pid_airspeed_throttle,
            self.pid_airspeed_pitch,
        ):
            controller.reset()
        self.xi_damper = 0.0

    def roll_hold_with_aileron(self, roll_ref: float, roll: float, p: float) -> float:
        """Compute the aileron deflection needed to hold the desired roll angle.

        Args:
            roll_ref: Desired roll angle (rad).
            roll: Current roll angle (rad).
            p: Current x-axis roll rate (rad/s).

        Returns:
            The computed aileron deflection (rad), clipped to the allowed range.
        """
        delta_a = (
            self.trim_control.aileron
            + self.config.kp_roll_aileron * (roll_ref - roll)
            - self.config.kd_roll_aileron * p
        )
        return np.clip(delta_a, self.config.min_aileron, self.config.max_aileron)

    def pitch_hold_with_elevator(
        self, pitch_ref: float, pitch: float, q: float
    ) -> float:
        """Compute the elevator deflection needed to hold the desired pitch angle.

        Args:
            pitch_ref: Desired pitch angle (rad).
            pitch: Current pitch angle (rad).
            q: Current y-axis pitch rate (rad/s).

        Returns:
            The computed elevator deflection (rad), clipped to the allowed range.
        """
        delta_e = (
            self.trim_control.elevator
            + self.config.kp_pitch_elevator * (pitch_ref - pitch)
            - self.config.kd_pitch_elevator * q
        )
        return np.clip(delta_e, self.config.min_elevator, self.config.max_elevator)

    def course_hold_with_roll(
        self, course_ref: float, course: float, dt: float
    ) -> float:
        """Compute the roll angle needed to maintain the desired course.

        Args:
            course_ref: Desired course angle (rad).
            course: Current course angle (rad).
            dt: Time step (s).

        Returns:
            The computed roll angle (rad).
        """
        course_error = diff_angle_pi(course_ref, course)
        roll_ref = self.pid_course_roll.update(course_error, dt)
        return roll_ref

    def sideslip_hold_with_rudder(self, beta: float, dt: float) -> float:
        """Compute the rudder deflection needed to correct the sideslip angle.

        Args:
            beta: Current sideslip angle (rad).
            dt: Time step (s).

        Returns:
            The computed rudder deflection (rad).
        """
        beta_error = 0.0 - beta
        delta_r = self.pid_sideslip_rudder.update(beta_error, dt)
        return delta_r

    def yaw_damper_with_rudder(self, r: float, dt: float) -> float:
        """Compute the rudder deflection needed for yaw damping.

        Args:
            r: Current z-axis yaw rate (rad/s).
            dt: Time step (s).

        Returns:
            The computed rudder deflection (rad).
        """
        Ts = self.config.Ts_damper or 5.0 * dt
        self.xi_damper = self.xi_damper + Ts * (
            -self.config.pwo_damper * self.xi_damper + self.config.kr_damper * r
        )
        delta_r = -self.config.pwo_damper * self.xi_damper + self.config.kr_damper * r
        return delta_r

    def turn_coordination_with_rudder(
        self, yaw_rate: float, Vg: float, roll: float, dt: float
    ) -> float:
        """Compute rudder deflection for coordinated turns.

        Args:
            yaw_rate: Current body yaw rate (rad/s).
            Vg: Ground speed (m/s).
            roll: Current roll angle (rad).
            dt: Time step (s).

        Returns:
            The computed rudder deflection (rad) for turn coordination.
        """
        yaw_rate_ref = g * roll / Vg if Vg > 0.0 else 0.0
        yaw_rate_error = yaw_rate_ref - yaw_rate
        delta_r = self.pid_turn_coord.update(yaw_rate_error, dt)
        return self.trim_control.rudder - delta_r  # rudder positive deflection for left turn

    def altitude_hold_with_pitch(self, h_ref: float, h: float, dt: float) -> float:
        """Compute the pitch angle needed to maintain the desired altitude.

        Args:
            h_ref: Desired altitude (m).
            h: Current altitude (m).
            dt: Time step (s).

        Returns:
            The computed pitch angle (rad).
        """
        altitude_error = h_ref - h
        pitch_ref = self.pid_altitude_pitch.update(altitude_error, dt)
        return pitch_ref

    def airspeed_hold_with_throttle(
        self, Va_ref: float, Va: float, dt: float, delta_t_trim: float = 0.0
    ) -> float:
        """Compute the throttle setting needed to maintain the desired airspeed.

        Args:
            Va_ref: Desired airspeed (m/s).
            Va: Current airspeed (m/s).
            dt: Time step (s).
            delta_t_trim: Trimmed throttle setting to adjust the output (default is
                0.0).

        Returns:
            The computed throttle setting (percentage), clipped to the allowed range.
        """
        Va_error = Va_ref - Va
        delta_t = self.pid_airspeed_throttle.update(Va_error, dt)
        delta_t = np.clip(
            delta_t + delta_t_trim, self.config.min_throttle, self.config.max_throttle
        )
        return delta_t

    def airspeed_hold_with_pitch(self, Va_ref: float, Va: float, dt: float) -> float:
        """Compute the pitch angle needed to maintain the desired airspeed.

        Args:
            Va_ref: Desired airspeed (m/s).
            Va: Current airspeed (m/s).
            dt: Time step (s).

        Returns:
            The computed pitch angle (rad).
        """
        Va_error = Va_ref - Va
        pitch_ref = self.pid_airspeed_pitch.update(Va_error, dt)
        return pitch_ref
