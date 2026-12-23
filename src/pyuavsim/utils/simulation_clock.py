"""Track simulation time and elapsed real time."""

import time


class SimulationClock:
    def __init__(self, dt: float) -> None:
        if not 0.0 < dt < float("inf"):
            raise ValueError("dt must be finite and positive.")
        self.dt = dt
        self.time = 0.0
        self.step = 0
        self._start = time.monotonic()

    def tick(self) -> None:
        """Advance the simulation by one timestep."""
        self.time += self.dt
        self.step += 1

    @property
    def elapsed_real(self) -> float:
        """Elapsed real time in seconds."""
        return time.monotonic() - self._start
