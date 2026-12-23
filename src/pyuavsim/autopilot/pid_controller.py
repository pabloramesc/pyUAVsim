"""Implement proportional-integral-derivative control."""

import numpy as np

EPSILON = 1e-12  # a constant that is almost zero


class PIDController:
    """A PID (Proportional-Integral-Derivative) controller implementation.

    Attributes:
        kp: Proportional gain.
        ki: Integral gain.
        kd: Derivative gain.
        bias: Constant feedforward contribution to the controller output.
        tau: Time constant for derivative filtering.
        saturate: Function to apply output saturation.
        prev_error: Previous error value for derivative calculation.
        prev_intg: Previous integral value for integral calculation.
        prev_diff: Previous derivative value for derivative calculation.

    Methods:
        update(command, state, dt): Updates the PID controller and computes the control
            output.
        reset(): Resets the PID controller state.
    """

    def __init__(
        self, kp: float = 0.0, ki: float = 0.0, kd: float = 0.0, **kwargs
    ) -> None:
        """Initialize the PIDController class.

        Args:
            kp: Proportional gain, by default 0.0.
            ki: Integral gain, by default 0.0.
            kd: Derivative gain, by default 0.0.
            bias: Constant feedforward contribution, by default 0.0.
            tau: Time constant for derivative filtering, by default 5 times the time
                step (dt).
            max_output: Maximum output value for saturation, by default None (no
                saturation).
            min_output: Minimum output value for saturation, by default None (no
                saturation).
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.bias = kwargs.get("bias", 0.0)
        self.tau = kwargs.get("tau")
        self.max_output = kwargs.get("max_output")
        self.min_output = kwargs.get("min_output")

        self.reset()

    @staticmethod
    def integrate(error: float, error_prev: float, intg_prev: float, dt: float):
        """Computes the integral of the error using the trapezoidal rule.

        Args:
            error: Current error value.
            error_prev: Previous error value.
            intg_prev: Previous integral value.
            dt: Time step.

        Returns:
            Updated integral value.
        """
        return intg_prev + dt / 2.0 * (error + error_prev)

    @staticmethod
    def differentiate(
        error: float, error_prev: float, diff_prev: float, dt: float, tau: float = None
    ):
        """Computes the derivative of the error with filtering.

        Args:
            error: Current error value.
            error_prev: Previous error value.
            diff_prev: Previous derivative value.
            dt: Time step.
            tau: Time constant for filtering, by default calculated as 5 times dt.

        Returns:
            Updated derivative value.
        """
        if tau is None:
            tau = 5.0 * dt
        alpha = (2.0 * tau - dt) / (2.0 * tau + dt)
        return alpha * diff_prev + (2.0 / (2.0 * tau + dt)) * (error - error_prev)

    def update(self, error: float, dt):
        """Updates the PID controller with a new command and state, computes the control output.

        Args:
            error: Error to minimize with the controller, calculated as `error = x_ref -
                x`
            dt: Time step.

        Returns:
            The control output.
        """
        # Feedforward and proportional term
        u = self.bias + self.kp * error

        # Integral term
        if np.abs(self.ki) > EPSILON:
            self.prev_intg = self.integrate(error, self.prev_error, self.prev_intg, dt)
            u += self.ki * self.prev_intg

        # Derivative term
        if np.abs(self.kd) > EPSILON:
            self.prev_diff = self.differentiate(
                error, self.prev_error, self.prev_diff, dt, self.tau
            )
            u += self.kd * self.prev_diff

        self.prev_error = error

        # Saturate output
        u_unsat = u
        u = np.clip(u, self.min_output, self.max_output)

        # Anti-windup
        if np.abs(self.ki) > EPSILON:
            self.prev_intg += dt / self.ki * (u - u_unsat)

        return u

    def reset(self):
        """Resets the PID controller state (error, integral, derivative)."""
        self.prev_error = 0.0
        self.prev_intg = 0.0
        self.prev_diff = 0.0
