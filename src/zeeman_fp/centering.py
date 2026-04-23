from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from .config import PipelineConfig
from .models import ImageRecord
from .preprocessing import PreprocessedImage


@dataclass(frozen=True)
class CenterDetectionResult:
    image_id: str
    geometry: str
    center_x_px: float
    center_y_px: float
    center_source: str
    auto_center_x_px: float
    auto_center_y_px: float
    confidence: float
    quality_flag: str
    manual_auto_distance_px: float | None
    search_scores: np.ndarray
    search_x: np.ndarray
    search_y: np.ndarray
    initial_center_x_px: float
    initial_center_y_px: float


def _initial_center_estimate(image: np.ndarray) -> tuple[float, float]:
    gy, gx = np.gradient(image.astype(np.float32))
    grad_mag = np.hypot(gx, gy)
    threshold = np.percentile(grad_mag, 75.0)
    weights = np.where(grad_mag >= threshold, grad_mag, 0.0)

    h, w = image.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    total = float(weights.sum())

    if total < 1e-8:
        intensity = image.astype(np.float32)
        total_i = float(intensity.sum())
        if total_i < 1e-8:
            return (w / 2.0, h / 2.0)
        cx = float((xx * intensity).sum() / total_i)
        cy = float((yy * intensity).sum() / total_i)
        return (cx, cy)

    cx = float((xx * weights).sum() / total)
    cy = float((yy * weights).sum() / total)
    return (cx, cy)


def _radial_sharpness_score(image: np.ndarray, cx: float, cy: float) -> float:
    h, w = image.shape
    max_r = int(min(cx, cy, (w - 1) - cx, (h - 1) - cy))
    if max_r < 20:
        return -1.0

    yy, xx = np.indices((h, w), dtype=np.float32)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_idx = rr.astype(np.int32)
    valid = r_idx <= max_r
    r_flat = r_idx[valid]
    i_flat = image[valid]

    sum_i = np.bincount(r_flat, weights=i_flat, minlength=max_r + 1)
    count_i = np.bincount(r_flat, minlength=max_r + 1)
    profile = sum_i / np.maximum(count_i, 1)
    profile = gaussian_filter1d(profile.astype(np.float32), sigma=1.2)
    deriv = np.diff(profile)

    peaks, props = find_peaks(profile, prominence=0.01, distance=3)
    if len(peaks) == 0:
        peak_prom = 0.0
    else:
        peak_prom = float(np.median(props["prominences"]))

    sharpness = float(np.std(deriv))
    score = sharpness * (1.0 + 5.0 * peak_prom) + (0.02 * len(peaks))
    return score


def _build_search_grid(
    image: np.ndarray,
    cx0: float,
    cy0: float,
    search_radius_px: int,
    step_px: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = image.shape
    xs = np.arange(cx0 - search_radius_px, cx0 + search_radius_px + step_px, step_px)
    ys = np.arange(cy0 - search_radius_px, cy0 + search_radius_px + step_px, step_px)
    xs = np.clip(xs, 0, w - 1)
    ys = np.clip(ys, 0, h - 1)
    xs = np.unique(xs.astype(np.float32))
    ys = np.unique(ys.astype(np.float32))

    scores = np.zeros((len(ys), len(xs)), dtype=np.float32)
    for iy, yy in enumerate(ys):
        for ix, xx in enumerate(xs):
            scores[iy, ix] = _radial_sharpness_score(image, float(xx), float(yy))
    return xs, ys, scores


def _confidence_from_scores(scores: np.ndarray) -> float:
    finite = scores[np.isfinite(scores)]
    if finite.size < 3:
        return 0.0

    s_best = float(np.max(finite))
    s_med = float(np.median(finite))
    s_std = float(np.std(finite))
    if s_std < 1e-9:
        return 0.0
    z = (s_best - s_med) / s_std
    conf = float(np.tanh(max(0.0, z) / 3.0))
    return min(max(conf, 0.0), 1.0)


def detect_center(
    config: PipelineConfig,
    record: ImageRecord,
    preprocessed: PreprocessedImage,
) -> CenterDetectionResult:
    """
    Estimate Fabry-Perot center by maximizing radial-profile sharpness.

    Symmetry/sharpness optimization is preferred over brightest-pixel picks:
    ring systems can have bright local spots that are not the true center.
    """
    # Manual centers take precedence and bypass automatic scoring entirely.
    if record.manual_center is not None:
        mx, my = record.manual_center
        return CenterDetectionResult(
            image_id=record.image_id,
            geometry=record.geometry,
            center_x_px=float(mx),
            center_y_px=float(my),
            center_source="manual_override",
            auto_center_x_px=float(mx),
            auto_center_y_px=float(my),
            confidence=1.0,
            quality_flag="ok",
            manual_auto_distance_px=0.0,
            search_scores=np.array([[1.0]], dtype=np.float32),
            search_x=np.array([float(mx)], dtype=np.float32),
            search_y=np.array([float(my)], dtype=np.float32),
            initial_center_x_px=float(mx),
            initial_center_y_px=float(my),
        )

    image = preprocessed.image_working
    cx0, cy0 = _initial_center_estimate(image)
    xs, ys, scores = _build_search_grid(
        image=image,
        cx0=cx0,
        cy0=cy0,
        search_radius_px=config.centering.search_radius_px,
        step_px=max(1, config.centering.grid_step_px),
    )

    best_idx = np.unravel_index(np.argmax(scores), scores.shape)
    auto_cx_local = float(xs[best_idx[1]])
    auto_cy_local = float(ys[best_idx[0]])
    confidence = _confidence_from_scores(scores)

    auto_cx = auto_cx_local + preprocessed.crop_offset_x
    auto_cy = auto_cy_local + preprocessed.crop_offset_y

    final_source = "automatic"
    final_cx = auto_cx
    final_cy = auto_cy
    manual_auto_dist: float | None = None
    quality_flag = "ok"

    if confidence < config.centering.min_confidence:
        if quality_flag == "ok":
            quality_flag = "low_confidence"
        else:
            quality_flag = f"{quality_flag}|low_confidence"

    return CenterDetectionResult(
        image_id=record.image_id,
        geometry=record.geometry,
        center_x_px=float(final_cx),
        center_y_px=float(final_cy),
        center_source=final_source,
        auto_center_x_px=float(auto_cx),
        auto_center_y_px=float(auto_cy),
        confidence=float(confidence),
        quality_flag=quality_flag,
        manual_auto_distance_px=manual_auto_dist,
        search_scores=scores,
        search_x=xs + preprocessed.crop_offset_x,
        search_y=ys + preprocessed.crop_offset_y,
        initial_center_x_px=float(cx0 + preprocessed.crop_offset_x),
        initial_center_y_px=float(cy0 + preprocessed.crop_offset_y),
    )
