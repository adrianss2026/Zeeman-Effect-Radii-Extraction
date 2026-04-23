from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import PipelineConfig
from .models import LoadedImage


@dataclass(frozen=True)
class PreprocessedImage:
    image_id: str
    geometry: str
    image_original_gray: np.ndarray
    image_working: np.ndarray
    crop_offset_x: int
    crop_offset_y: int


def _select_channel(image_bgr: np.ndarray, channel_mode: str) -> np.ndarray:
    if channel_mode == "grayscale":
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if channel_mode == "green":
        return image_bgr[:, :, 1]
    raise ValueError(
        f"Unsupported channel_mode '{channel_mode}'. Use 'grayscale' or 'green'."
    )


def _normalize(image: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(image, [1.0, 99.0])
    if hi <= lo:
        return np.zeros_like(image, dtype=np.float32)
    x = np.clip(image, lo, hi)
    return ((x - lo) / (hi - lo)).astype(np.float32)


def preprocess_image(config: PipelineConfig, loaded: LoadedImage) -> PreprocessedImage:
    """
    Prepare images for reliable center estimation of concentric rings.

    Accurate center estimates are critical because radial averaging assumes the
    chosen center is the true interference origin; center errors smear ring peaks.
    """
    gray = _select_channel(loaded.image_bgr, config.preprocessing.channel_mode)
    h, w = gray.shape[:2]
    x0, y0 = 0, 0
    x1, y1 = w, h

    if config.preprocessing.crop.enabled:
        x0 = max(0, config.preprocessing.crop.x_min)
        y0 = max(0, config.preprocessing.crop.y_min)
        x1 = w if config.preprocessing.crop.x_max < 0 else min(w, config.preprocessing.crop.x_max)
        y1 = h if config.preprocessing.crop.y_max < 0 else min(h, config.preprocessing.crop.y_max)
        if x1 - x0 < 20 or y1 - y0 < 20:
            raise ValueError(
                f"Invalid crop for {loaded.record.image_id}: {(x0, x1, y0, y1)}"
            )
        gray = gray[y0:y1, x0:x1]

    working = gray.astype(np.float32)
    if config.preprocessing.normalize_intensity:
        working = _normalize(working)
    else:
        max_val = float(np.max(working)) if working.size else 1.0
        working = (working / max(max_val, 1e-6)).astype(np.float32)

    if config.preprocessing.gaussian_sigma_px > 0:
        working = cv2.GaussianBlur(
            working,
            ksize=(0, 0),
            sigmaX=config.preprocessing.gaussian_sigma_px,
            sigmaY=config.preprocessing.gaussian_sigma_px,
        )

    return PreprocessedImage(
        image_id=loaded.record.image_id,
        geometry=loaded.record.geometry,
        image_original_gray=_select_channel(loaded.image_bgr, config.preprocessing.channel_mode),
        image_working=working,
        crop_offset_x=x0,
        crop_offset_y=y0,
    )
