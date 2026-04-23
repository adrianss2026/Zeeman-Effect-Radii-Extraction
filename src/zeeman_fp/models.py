from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    file_name: str
    geometry: str
    magnetic_field_mT: float
    trial_index: int
    manual_center_x: Optional[float]
    manual_center_y: Optional[float]
    notes: str

    @property
    def manual_center(self) -> Optional[tuple[float, float]]:
        if self.manual_center_x is None or self.manual_center_y is None:
            return None
        return (self.manual_center_x, self.manual_center_y)


@dataclass(frozen=True)
class LoadedImage:
    record: ImageRecord
    image_path: Path
    image_bgr: "np.ndarray"
