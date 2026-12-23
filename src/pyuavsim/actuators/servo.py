"""Rate-limited first-order control surface servo."""

import math


class Servo:
    """Position servo with angles in radians and rate in radians per second.

    Default parameters approximate small aircraft servo response and loaded
    slew rate, based on a measured UAV servo model (doi:10.3390/electronics9020364)
    and the Hitec D951TW speed specification.
    """

    def __init__(
        self,
        time_constant: float = 0.03,
        max_rate: float = math.radians(300.0),
        min_position: float = math.radians(-45.0),
        max_position: float = math.radians(45.0),
    ) -> None:
        if not 0.0 < time_constant < math.inf:
            raise ValueError("time_constant must be finite and positive.")
        if not 0.0 < max_rate < math.inf:
            raise ValueError("max_rate must be finite and positive.")
        if not -math.inf < min_position < max_position < math.inf:
            raise ValueError("Servo position limits must be finite and ordered.")
        self.time_constant = time_constant
        self.max_rate = max_rate
        self.min_position = min_position
        self.max_position = max_position
        self.reset()

    def reset(self, position: float = 0.0) -> None:
        """Set the initial position within the mechanical limits."""
        if not math.isfinite(position):
            raise ValueError("Servo position must be finite.")
        self.position = min(max(position, self.min_position), self.max_position)

    def update(self, command: float, dt: float) -> float:
        """Advance the servo with a constant command over the timestep."""
        if not 0.0 < dt < math.inf:
            raise ValueError("dt must be finite and positive.")
        if not math.isfinite(command):
            raise ValueError("Servo command must be finite.")

        target = min(max(command, self.min_position), self.max_position)
        error = target - self.position
        # Slew at the rate limit until the first-order response becomes slower.
        transition_error = self.max_rate * self.time_constant
        slew_time = max(0.0, (abs(error) - transition_error) / self.max_rate)
        if dt <= slew_time:
            self.position += math.copysign(self.max_rate * dt, error)
        else:
            remaining = min(abs(error), transition_error)
            remaining *= math.exp(-(dt - slew_time) / self.time_constant)
            self.position = target - math.copysign(remaining, error)
        return self.position
