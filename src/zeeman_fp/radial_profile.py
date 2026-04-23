from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RadialProfileConfig


@dataclass(frozen=True)
class RadialProfileResult:
    radius_px: np.ndarray
    intensity_mean: np.ndarray
    intensity_std: np.ndarray
    counts: np.ndarray
    max_radius_px: int


def _in_excluded_sector(theta_deg: np.ndarray, sectors: tuple[tuple[float, float], ...]) -> np.ndarray:
    if not sectors:
        return np.zeros_like(theta_deg, dtype=bool)

    mask = np.zeros_like(theta_deg, dtype=bool)
    theta = np.mod(theta_deg, 360.0)
    for start, end in sectors:
        a = float(np.mod(start, 360.0))
        b = float(np.mod(end, 360.0))
        if a <= b:
            mask |= (theta >= a) & (theta <= b)
        else:
            # Wrap-around sector, e.g. 330..20 degrees.
            mask |= (theta >= a) | (theta <= b)
    return mask


def compute_radial_profile(
    image: np.ndarray,
    center_x_px: float,
    center_y_px: float,
    config: RadialProfileConfig,
) -> RadialProfileResult:
    """
    Compute radial profile I(r) by angular averaging around the ring center.

    For concentric Fabry-Perot rings, angle-averaging boosts SNR because ring
    information is radial while many noise/artifact patterns are non-radial.
    """
    h, w = image.shape
    cx = float(center_x_px)
    cy = float(center_y_px)

    max_r = int(min(cx, cy, (w - 1) - cx, (h - 1) - cy))
    if max_r < 10:
        raise ValueError(
            f"Center too close to edge for stable radial profile: ({cx:.2f}, {cy:.2f})."
        )

    yy, xx = np.indices((h, w), dtype=np.float32)
    dx = xx - cx
    dy = yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    theta_deg = np.degrees(np.arctan2(dy, dx))
    excluded = _in_excluded_sector(theta_deg, config.exclude_sectors_deg)

    r_idx = rr.astype(np.int32)
    valid = (r_idx >= 0) & (r_idx <= max_r) & (~excluded)
    r_flat = r_idx[valid]
    i_flat = image[valid].astype(np.float32)

    sum_i = np.bincount(r_flat, weights=i_flat, minlength=max_r + 1)
    sum_i2 = np.bincount(r_flat, weights=i_flat * i_flat, minlength=max_r + 1)
    count_i = np.bincount(r_flat, minlength=max_r + 1).astype(np.int32)

    mean_i = sum_i / np.maximum(count_i, 1)
    var_i = np.maximum(sum_i2 / np.maximum(count_i, 1) - mean_i**2, 0.0)
    std_i = np.sqrt(var_i)

    return RadialProfileResult(
        radius_px=np.arange(max_r + 1, dtype=np.float32),
        intensity_mean=mean_i.astype(np.float32),
        intensity_std=std_i.astype(np.float32),
        counts=count_i,
        max_radius_px=max_r,
    )
