from __future__ import annotations

import numpy as np


def sigma_r_squared(radius: float, sigma_radius: float) -> float:
    """Propagate uncertainty for y = r^2."""
    return float(abs(2.0 * radius * sigma_radius))


def sigma_difference(sigma_a: float, sigma_b: float) -> float:
    """Propagate uncertainty for y = a - b (independent errors)."""
    return float(np.sqrt(sigma_a * sigma_a + sigma_b * sigma_b))


def sigma_ratio(
    numerator: float,
    sigma_numerator: float,
    denominator: float,
    sigma_denominator: float,
) -> float | None:
    """Propagate uncertainty for q = numerator / denominator."""
    if abs(denominator) < 1e-15:
        return None
    q = numerator / denominator
    if abs(numerator) < 1e-15:
        # For near-zero numerator, retain only denominator contribution.
        return float(abs(q) * abs(sigma_denominator / denominator))
    rel2 = (sigma_numerator / numerator) ** 2 + (sigma_denominator / denominator) ** 2
    return float(abs(q) * np.sqrt(max(rel2, 0.0)))
