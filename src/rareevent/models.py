"""Asset price models."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlackScholes:
    """Black-Scholes model under the risk-neutral measure."""

    s0: float = 100.0
    r: float = 0.05
    sigma: float = 0.2
    T: float = 1.0

    def terminal(self, z):
        """Map standard normals ``z`` to S_T (exact, no discretisation bias)."""
        drift = (self.r - 0.5 * self.sigma**2) * self.T
        return self.s0 * np.exp(drift + self.sigma * np.sqrt(self.T) * z)

    def paths(self, z):
        """Exact prices at t_i = i T / m from standard normals of shape (..., m)."""
        m = z.shape[-1]
        dt = self.T / m
        increments = ((self.r - 0.5 * self.sigma**2) * dt
                      + self.sigma * np.sqrt(dt) * z)
        return self.s0 * np.exp(np.cumsum(increments, axis=-1))
