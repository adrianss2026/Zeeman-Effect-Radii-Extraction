from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .config import PeakDetectionConfig


@dataclass(frozen=True)
class PeakRecord:
    peak_index: int
    radius_px: float
    height: float
    prominence: float
    quality_metric: float
    is_outer_peak: bool


@dataclass(frozen=True)
class PeakDetectionResult:
    peaks: list[PeakRecord]
    profile_smooth: np.ndarray
    profile_noise_sigma: float
    quality_flag: str


def _estimate_noise_sigma(profile: np.ndarray) -> float:
    d = np.diff(profile.astype(np.float64))
    if d.size == 0:
        return 0.0
    mad = np.median(np.abs(d - np.median(d)))
    sigma = 1.4826 * mad
    return float(max(sigma, 1e-8))


def _parabolic_subpixel_x(y1: float, y2: float, y3: float) -> float:
    denom = (y1 - 2.0 * y2 + y3)
    if abs(denom) < 1e-12:
        return 0.0
    dx = 0.5 * (y1 - y3) / denom
    return float(np.clip(dx, -1.0, 1.0))


def detect_ring_peaks(
    radius_px: np.ndarray,
    intensity: np.ndarray,
    config: PeakDetectionConfig,
) -> PeakDetectionResult:
    """
    Detect bright radial peaks and refine to subpixel radii.

    Subpixel refinement matters because small radius biases propagate into
    Zeeman splitting estimates when comparing neighboring ring positions.
    Poor centering or weak image contrast broadens/smears profile peaks,
    which naturally lowers prominence and quality metrics.
    """
    if radius_px.size != intensity.size:
        raise ValueError("radius and intensity arrays must have matching lengths.")
    if radius_px.size < 7:
        return PeakDetectionResult([], intensity.copy(), 0.0, "too_few_samples")

    y = intensity.astype(np.float32)
    y_smooth = gaussian_filter1d(y, sigma=max(0.0, config.smoothing_sigma_px))
    noise_sigma = _estimate_noise_sigma(y_smooth)
    min_prom = max(config.min_prominence_abs, config.min_prominence_snr * noise_sigma)

    # Ignore first few radii where central glow can dominate.
    inner_skip = 3
    peaks_idx, props = find_peaks(
        y_smooth[inner_skip:],
        prominence=min_prom,
        distance=max(1, config.min_peak_distance_px),
    )
    peaks_idx = peaks_idx + inner_skip

    peaks: list[PeakRecord] = []
    for k, idx in enumerate(peaks_idx):
        if idx <= 0 or idx >= len(y_smooth) - 1:
            continue
        dx = _parabolic_subpixel_x(
            float(y_smooth[idx - 1]),
            float(y_smooth[idx]),
            float(y_smooth[idx + 1]),
        )
        r_sub = float(radius_px[idx] + dx)
        h_sub = float(np.interp(r_sub, radius_px, y_smooth))
        prom = float(props["prominences"][k]) if "prominences" in props else 0.0

        second_deriv = float(y_smooth[idx - 1] - 2.0 * y_smooth[idx] + y_smooth[idx + 1])
        curvature = max(1e-8, -second_deriv)
        # Higher metric means cleaner, better-isolated, sharper peak.
        quality = float((prom / max(noise_sigma, 1e-8)) * (1.0 + curvature * 5.0))

        peaks.append(
            PeakRecord(
                peak_index=len(peaks),
                radius_px=r_sub,
                height=h_sub,
                prominence=prom,
                quality_metric=quality,
                is_outer_peak=False,
            )
        )

    # Sort by radius and mark outer-most peaks (last two if available).
    peaks.sort(key=lambda p: p.radius_px)
    peaks_marked: list[PeakRecord] = []
    for i, p in enumerate(peaks):
        is_outer = i >= max(0, len(peaks) - 2)
        peaks_marked.append(
            PeakRecord(
                peak_index=i,
                radius_px=p.radius_px,
                height=p.height,
                prominence=p.prominence,
                quality_metric=p.quality_metric,
                is_outer_peak=is_outer,
            )
        )

    flags: list[str] = []
    if len(peaks_marked) < config.min_peaks_per_image:
        flags.append("too_few_peaks")

    weak_count = sum(p.quality_metric < config.weak_peak_quality_min for p in peaks_marked)
    if weak_count > 0:
        flags.append("weak_or_ambiguous_peaks")

    outer_bad = any(
        p.is_outer_peak and p.quality_metric < config.outer_peak_quality_min
        for p in peaks_marked
    )
    if outer_bad:
        flags.append("outer_peaks_low_confidence")

    quality_flag = "ok" if not flags else "|".join(flags)
    return PeakDetectionResult(
        peaks=peaks_marked,
        profile_smooth=y_smooth.astype(np.float32),
        profile_noise_sigma=float(noise_sigma),
        quality_flag=quality_flag,
    )
