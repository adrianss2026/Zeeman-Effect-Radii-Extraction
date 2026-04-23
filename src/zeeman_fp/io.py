from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import pandas as pd

from .config import PipelineConfig
from .models import ImageRecord, LoadedImage

REQUIRED_COLUMNS = [
    "image_id",
    "file_name",
    "geometry",
    "magnetic_field_mT",
    "trial_index",
]

OPTIONAL_COLUMNS = [
    "manual_center_x",
    "manual_center_y",
    "notes",
]


class MetadataError(ValueError):
    pass


def load_metadata(config: PipelineConfig) -> pd.DataFrame:
    metadata_path = config.paths.metadata_csv
    if not metadata_path.exists():
        raise MetadataError(f"Metadata file not found: {metadata_path}")

    df = pd.read_csv(metadata_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise MetadataError(f"Missing required metadata columns: {missing}")

    for col in OPTIONAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    df["geometry"] = df["geometry"].astype(str).str.strip().str.lower()
    allowed_geometries = set(config.analysis.geometries.keys())
    bad_geometry = sorted(set(df["geometry"]) - allowed_geometries)
    if bad_geometry:
        raise MetadataError(
            f"Unknown geometry values {bad_geometry}. Allowed: {sorted(allowed_geometries)}"
        )

    df["image_id"] = df["image_id"].astype(str).str.strip()
    if df["image_id"].duplicated().any():
        dupes = df.loc[df["image_id"].duplicated(), "image_id"].tolist()
        raise MetadataError(f"Duplicate image_id values found: {dupes[:10]}")

    df["file_name"] = df["file_name"].astype(str).str.strip()
    df["magnetic_field_mT"] = pd.to_numeric(df["magnetic_field_mT"], errors="raise")
    df["trial_index"] = pd.to_numeric(df["trial_index"], errors="raise").astype(int)
    df["manual_center_x"] = pd.to_numeric(df["manual_center_x"], errors="coerce")
    df["manual_center_y"] = pd.to_numeric(df["manual_center_y"], errors="coerce")
    df["notes"] = df["notes"].fillna("").astype(str)

    return df


def _validate_extensions(file_names: Iterable[str], allowed_exts: tuple[str, ...]) -> None:
    bad = []
    for name in file_names:
        ext = Path(name).suffix.lower()
        if ext not in allowed_exts:
            bad.append(name)
    if bad:
        raise MetadataError(
            f"Unsupported image extension for {len(bad)} file(s). "
            f"Allowed: {allowed_exts}. Examples: {bad[:5]}"
        )


def build_image_records(df: pd.DataFrame) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    for _, row in df.iterrows():
        records.append(
            ImageRecord(
                image_id=row["image_id"],
                file_name=row["file_name"],
                geometry=row["geometry"],
                magnetic_field_mT=float(row["magnetic_field_mT"]),
                trial_index=int(row["trial_index"]),
                manual_center_x=(
                    float(row["manual_center_x"])
                    if pd.notna(row["manual_center_x"])
                    else None
                ),
                manual_center_y=(
                    float(row["manual_center_y"])
                    if pd.notna(row["manual_center_y"])
                    else None
                ),
                notes=row["notes"],
            )
        )
    return records


def load_images(config: PipelineConfig, records: list[ImageRecord]) -> list[LoadedImage]:
    raw_dir = config.paths.raw_image_dir
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw image directory not found: {raw_dir}")

    _validate_extensions((r.file_name for r in records), config.analysis.image_extensions)
    loaded: list[LoadedImage] = []

    for record in records:
        image_path = raw_dir / record.file_name
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found for {record.image_id}: {image_path}")

        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Failed to read image for {record.image_id}: {image_path}")

        loaded.append(
            LoadedImage(
                record=record,
                image_path=image_path,
                image_bgr=image_bgr,
            )
        )
    return loaded
