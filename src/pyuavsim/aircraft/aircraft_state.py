"""Represent aircraft state and derived flight quantities."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from pyuavsim.environment.environment import EnvironmentConditions
from pyuavsim.math.kinematics import euler_kinematics
from pyuavsim.math.rotation import (
    euler2quat,
    quat2euler,
    rot_matrix_quat,
    rot_matrix_wind,
    rot_matrix_zyx,
)


@dataclass(frozen=True, eq=False)
class AircraftState:
    """Frozen snapshot of aircraft state and derived flight quantities.

    Treat the arrays as read-only to keep cached properties consistent.

    Attributes:
        x: State vector [pn, pe, pd, u, v, w, roll, pitch, yaw, p, q, r]
            for Euler angles, or [pn, pe, pd, u, v, w, q0, q1, q2, q3, p, q, r]
            for quaternions. Defaults to a stationary aircraft with level attitude.
        x_dot: State time derivative, matching the shape of x. Defaults to zero.
        conditions: Sampled atmospheric properties and wind velocity in NED.
        use_quat: Use quaternion attitude representation.
        rho: Sampled air density.
        R_vb: Rotation matrix from vehicle frame to body frame.
        R_wb: Rotation matrix from wind frame to body frame.
        R_sb: Rotation matrix from stability frame to body frame.
    """

    x: np.ndarray
    x_dot: np.ndarray
    conditions: EnvironmentConditions
    use_quat: bool

    def __init__(
        self,
        x: np.ndarray | None = None,
        x_dot: np.ndarray | None = None,
        wind: np.ndarray | None = None,
        use_quat: bool = False,
        *,
        conditions: EnvironmentConditions | None = None,
    ) -> None:
        """Construct a state, filling in omitted inputs."""
        object.__setattr__(self, "use_quat", use_quat)
        size = 13 if use_quat else 12
        if x is None:
            x = np.zeros(size)
            if use_quat:
                x[6] = 1.0
        x_dot = np.zeros(size) if x_dot is None else x_dot
        self._check_state_array(x)
        self._check_state_array(x_dot)
        if wind is not None:
            self._check_wind_array(wind)
            if conditions is not None:
                raise ValueError("Specify wind through conditions or wind, not both.")
            conditions = EnvironmentConditions(wind=wind)
        if conditions is None:
            conditions = EnvironmentConditions()

        object.__setattr__(self, "x", np.array(x, copy=True))
        object.__setattr__(self, "x_dot", np.array(x_dot, copy=True))
        object.__setattr__(self, "conditions", conditions)

    def _check_state_array(self, x: np.ndarray) -> None:
        if not isinstance(x, np.ndarray):
            raise ValueError("type must be a numpy array!")
        expected_shape = (13,) if self.use_quat else (12,)
        if x.shape != expected_shape:
            raise ValueError(f"shape must be {expected_shape}")

    def _check_wind_array(self, w: np.ndarray) -> None:
        if not isinstance(w, np.ndarray):
            raise ValueError("type must be a numpy array!")
        if w.shape != (3,):
            raise ValueError("shape must be (3,)")

    @property
    def rho(self) -> float:
        """Sampled air density in kg/m³."""
        return self.conditions.atmosphere.density

    @property
    def wind(self) -> np.ndarray:
        """Sampled wind velocity in NED coordinates, in m/s."""
        return self.conditions.wind

    @cached_property
    def R_vb(self) -> np.ndarray:
        """Rotation matrix from vehicle frame to body frame."""
        if self.use_quat:
            return rot_matrix_quat(self.quaternions)
        return rot_matrix_zyx(self.attitude_angles)

    @cached_property
    def R_wb(self) -> np.ndarray:
        """Rotation matrix from wind frame to body frame."""
        return rot_matrix_wind(self.alpha, self.beta)

    @cached_property
    def R_sb(self) -> np.ndarray:
        """Rotation matrix from stability frame to body frame."""
        return rot_matrix_wind(self.alpha, 0.0)

    @property
    def ned_position(self) -> np.ndarray:
        """3-size array with NED frame position [pn, pe, pd] in meters."""
        return self.x[0:3]

    @property
    def body_velocity(self) -> np.ndarray:
        """3-size array with body frame velocity [u, v, w] in m/s."""
        return self.x[3:6]

    @property
    def quaternions(self) -> np.ndarray:
        """3-size array with orientation quaternions [q0, q1, q2, q3]."""
        if self.use_quat:
            return self.x[6:10]
        else:
            return euler2quat(self.x[6:9])

    @property
    def attitude_angles(self) -> np.ndarray:
        """3-size array with attitude angles [roll, pitch, yaw] in radians."""
        if self.use_quat:
            return quat2euler(self.x[6:10])
        else:
            return self.x[6:9]

    @property
    def angular_rates(self) -> np.ndarray:
        """3-size array with angular rates [p, q, r] in radians/s."""
        if self.use_quat:
            return self.x[10:13]
        else:
            return self.x[9:12]

    @property
    def attitude_rates(self) -> np.ndarray:
        """3-size array with attitude rates d(roll, pitch, yaw)/dt in radians/s."""
        R_euler = euler_kinematics(self.attitude_angles)
        return R_euler @ self.angular_rates

    @property
    def pn(self) -> float:
        """North position (meters)."""
        return self.x[0]

    @property
    def pe(self) -> float:
        """East position (meters)."""
        return self.x[1]

    @property
    def pd(self) -> float:
        """Down position (meters)."""
        return self.x[2]

    @property
    def u(self) -> float:
        """Velocity in body frame x-direction (m/s)."""
        return self.x[3]

    @property
    def v(self) -> float:
        """Velocity in body frame y-direction (m/s)."""
        return self.x[4]

    @property
    def w(self) -> float:
        """Velocity in body frame z-direction (m/s)."""
        return self.x[5]

    @property
    def roll(self) -> float:
        """Roll angle (radians)."""
        return self.attitude_angles[0]

    @property
    def pitch(self) -> float:
        """Pitch angle (radians)."""
        return self.attitude_angles[1]

    @property
    def yaw(self) -> float:
        """Yaw angle (radians)."""
        return self.attitude_angles[2]

    @property
    def p(self) -> float:
        """x-axis rate (radians/s)."""
        return self.angular_rates[0]

    @property
    def q(self) -> float:
        """t-axis rate (radians/s)."""
        return self.angular_rates[1]

    @property
    def r(self) -> float:
        """z-axis rate (radians/s)."""
        return self.angular_rates[2]

    @property
    def roll_rate(self) -> float:
        """Roll rate (radians/s)."""
        return self.attitude_rates[0]

    @property
    def pitch_rate(self) -> float:
        """Pitch rate (radians/s)."""
        return self.attitude_rates[1]

    @property
    def yaw_rate(self) -> float:
        """Yaw rate (radians/s)."""
        return self.attitude_rates[2]

    @property
    def altitude(self) -> float:
        """Vertical distance to inertial frame (NED) in meters."""
        return -self.pd

    @property
    def body_wind(self) -> np.ndarray:
        """3-size array with body frame wind vector [wx, wy, wz] in m/s."""
        return self.R_vb @ self.wind

    @property
    def body_airspeed(self) -> np.ndarray:
        """3-size array with body frame airspeed vector [ur, vr, wr] in m/s."""
        return self.body_velocity - self.body_wind

    @property
    def airspeed(self) -> float:
        """Airspeed value (m/s)."""
        return np.linalg.norm(self.body_airspeed).item() + 1e-12

    @property
    def alpha(self) -> float:
        """Angle of attack (rad)."""
        return np.arctan2(self.body_airspeed[2], self.body_airspeed[0])

    @property
    def beta(self) -> float:
        """Side-slip angle (rad)."""
        return np.arcsin(self.body_airspeed[1] / self.airspeed)

    @property
    def groundspeed(self) -> float:
        """Horizontal ground speed in m/s."""
        return np.linalg.norm(self.ned_velocity[:2]).item()

    @property
    def ned_velocity(self) -> np.ndarray:
        """3-size array with NED frame velocity [vn, ve, vd] in m/s."""
        return self.R_vb.T @ self.body_velocity

    @property
    def vspeed(self) -> float:
        """Vertical speed value in m/s."""
        return -self.ned_velocity[2]

    @property
    def course_angle(self) -> float:
        """Course angle (horizontal groundspeed direction relative to North) value in rads."""
        return np.arctan2(self.ned_velocity[1], self.ned_velocity[0])

    @property
    def path_angle(self) -> float:
        """Flight path angle relative to the horizontal plane, in radians."""
        return np.arctan2(self.vspeed, self.groundspeed).item()

    @property
    def crab_angle(self) -> float:
        """Crab angle (difference between the course angle and the heading or yaw angle) value in rads."""
        return self.course_angle - self.yaw

    @property
    def air_path_angle(self) -> float:
        """Air-mass-referenced flight path angle (difference between pitch angle and angle of attack) value in rads."""
        return self.pitch - self.beta

    @property
    def body_acceleration(self) -> np.ndarray:
        """3-size array with body frame accelerations [ax, ay, az] in m/s^2."""
        return self.x_dot[3:6]

    def __str__(self) -> str:
        """Return a string representation of the aircraft's state.

        Returns:
            A string representation of the aircraft's state
        """
        state_str = (
            f"Aircraft State:\n"
            f"- North Position (pn)  : {self.pn:.3f} m\n"
            f"- East Position (pe)   : {self.pe:.3f} m\n"
            f"- Down Position (pd)   : {self.pd:.3f} m\n"
            f"- Body Velocity (u)    : {self.u:.3f} m/s\n"
            f"- Body Velocity (v)    : {self.v:.3f} m/s\n"
            f"- Body Velocity (w)    : {self.w:.3f} m/s\n"
        )
        if self.use_quat:
            state_str += (
                f"- Quaternion (q0)      : {self.quaternions[0]:.5f}\n"
                f"- Quaternion (q1)      : {self.quaternions[1]:.5f}\n"
                f"- Quaternion (q2)      : {self.quaternions[2]:.5f}\n"
                f"- Quaternion (q3)      : {self.quaternions[3]:.5f}\n"
            )
        else:
            state_str += (
                f"- Roll Angle (roll)    : {np.rad2deg(self.roll):.3f} deg\n"
                f"- Pitch Angle (pitch)  : {np.rad2deg(self.pitch):.3f} deg\n"
                f"- Yaw Angle (yaw)      : {np.rad2deg(self.yaw):.3f} deg\n"
            )
        state_str += (
            f"- Roll Rate (p)        : {np.rad2deg(self.p):.3f} deg/s\n"
            f"- Pitch Rate (q)       : {np.rad2deg(self.q):.3f} deg/s\n"
            f"- Yaw Rate (r)         : {np.rad2deg(self.r):.3f} deg/s"
        )
        return state_str
