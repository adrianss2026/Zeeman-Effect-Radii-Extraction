from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .models import LoadedImage


@dataclass(frozen=True)
class QCItem:
    image_id: str
    severity: str
    code: str
    message: str


def run_stage1_qc(
    config: PipelineConfig,
    metadata_df: pd.DataFrame,
    loaded_images: list[LoadedImage],
) -> list[QCItem]:
    issues: list[QCItem] = []

    image_by_id = {li.record.image_id: li for li in loaded_images}
    for image_id, row in metadata_df.set_index("image_id").iterrows():
        li = image_by_id.get(image_id)
        if li is None:
            issues.append(
                QCItem(
                    image_id=image_id,
                    severity="error",
                    code="MISSING_IMAGE",
                    message="Metadata row has no matching loaded image.",
                )
            )
            continue

        image_gray = np.mean(li.image_bgr, axis=2)
        h, w = image_gray.shape[:2]
        if min(h, w) < config.quality_control.min_image_size_px:
            issues.append(
                QCItem(
                    image_id=image_id,
                    severity="warning",
                    code="SMALL_IMAGE",
                    message=(
                        f"Image shape {w}x{h} below min dimension "
                        f"{config.quality_control.min_image_size_px}px."
                    ),
                )
            )

        # Extreme clipping can compromise radial-profile peak reliability.
        p_low, p_high = np.percentile(image_gray, [0.5, 99.5])
        if p_high - p_low < 10:
            issues.append(
                QCItem(
                    image_id=image_id,
                    severity="warning",
                    code="LOW_CONTRAST",
                    message="Very low contrast; ring detection may be unreliable.",
                )
            )

        if pd.notna(row["manual_center_x"]) ^ pd.notna(row["manual_center_y"]):
            issues.append(
                QCItem(
                    image_id=image_id,
                    severity="error",
                    code="PARTIAL_MANUAL_CENTER",
                    message="manual_center_x and manual_center_y must be both set or both empty.",
                )
            )

    if config.quality_control.enforce_three_repeats_per_field:
        grouped = metadata_df.groupby(["geometry", "magnetic_field_mT"])["image_id"].count()
        bad_groups = grouped[grouped != 3]
        for (geometry, field), count in bad_groups.items():
            issues.append(
                QCItem(
                    image_id=f"{geometry}:{field}",
                    severity="warning",
                    code="REPEAT_COUNT_NE_3",
                    message=(
                        f"Expected 3 repeats but found {count} for geometry={geometry}, "
                        f"field={field} mT."
                    ),
                )
            )

    return issues


def qc_items_to_dataframe(items: list[QCItem]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "image_id": x.image_id,
                "severity": x.severity,
                "code": x.code,
                "message": x.message,
            }
            for x in items
        ]
    )


def save_qc_report(items: list[QCItem], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    qc_items_to_dataframe(items).to_csv(output_csv, index=False)
