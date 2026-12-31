"""Option payoffs (undiscounted)."""

import numpy as np


def call(s, strike):
    """European call payoff (S - K)^+."""
    return np.maximum(s - strike, 0.0)


def arithmetic_asian_call(paths, strike):
    """(mean of the monitored prices - K)^+, averaging over the last axis."""
    return call(paths.mean(axis=-1), strike)
