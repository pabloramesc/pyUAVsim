import numpy as np

from simulator.utils.types import FloatArray, FloatLike


class AlphaFilter:
    """First-order low-pass filter defined by its time constant in seconds."""

    def __init__(self, tau: float) -> None:
        if not np.isfinite(tau) or tau < 0.0:
            raise ValueError("A finite, nonnegative time constant is required.")

        self.tau = tau
        self.value: np.ndarray | None = None

    def reset(self) -> None:
        """Clear the filtered value for automatic reinitialization."""
        self.value = None

    def update(self, x: FloatLike | FloatArray, dt: float) -> np.ndarray:
        """Filter a sample using the elapsed time in seconds."""
        if not 0.0 < dt < float("inf"):
            raise ValueError("dt must be finite and positive.")

        sample = np.array(x, dtype=float)
        if self.value is None:
            self.value = sample
        else:
            alpha = np.exp(-dt / self.tau) if self.tau > 0.0 else 0.0
            self.value = alpha * self.value + (1.0 - alpha) * sample
        return self.value
