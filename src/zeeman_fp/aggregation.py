from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import AggregationConfig


@dataclass(frozen=True)
class AggregationBundle:
    aggregated_df: pd.DataFrame
    qc_flags_df: pd.DataFrame
    matched_peaks_df: pd.DataFrame


def _cluster_radii(group_df: pd.DataFrame, tolerance_px: float) -> list[pd.DataFrame]:
    rows = group_df.sort_values("radius_px").reset_index(drop=True)
    clusters: list[list[int]] = []
    current: list[int] = []
    last_r: float | None = None

    for i, r in enumerate(rows["radius_px"].to_numpy(dtype=float)):
        if last_r is None:
            current = [i]
            last_r = r
            continue
        if abs(r - last_r) <= tolerance_px:
            current.append(i)
        else:
            clusters.append(current)
            current = [i]
        last_r = r
    if current:
        clusters.append(current)

    return [rows.iloc[idxs].copy() for idxs in clusters]


def _reduce_duplicate_repeat_rows(cluster_df: pd.DataFrame) -> pd.DataFrame:
    # Keep one peak per repeat per cluster: highest quality metric wins.
    return (
        cluster_df.sort_values("quality_metric", ascending=False)
        .drop_duplicates(subset=["image_id"], keep="first")
        .sort_values("radius_px")
    )


def aggregate_repeat_radii(
    radii_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    config: AggregationConfig,
) -> AggregationBundle:
    """
    Aggregate repeat ring radii before downstream physics calculations.

    Repeat-level spread captures real measurement uncertainty; propagating this
    uncertainty is essential before using radius differences in Zeeman analysis.
    Careful ring-to-ring matching is critical because mismatched ring orders can
    corrupt squared-radius differences used later for physical parameter fits.
    """
    required_radii_cols = {"image_id", "geometry", "radius_px", "quality_metric"}
    missing_radii = required_radii_cols - set(radii_df.columns)
    if missing_radii:
        raise ValueError(f"Stage 3 radii table missing columns: {sorted(missing_radii)}")

    meta_cols = ["image_id", "geometry", "magnetic_field_mT", "trial_index"]
    merged = radii_df.merge(
        metadata_df[meta_cols],
        on=["image_id", "geometry"],
        how="left",
        validate="many_to_one",
    )
    if merged["magnetic_field_mT"].isna().any():
        bad = merged.loc[merged["magnetic_field_mT"].isna(), "image_id"].unique().tolist()
        raise ValueError(f"Some Stage 3 image_ids missing metadata mapping: {bad[:10]}")

    agg_rows: list[dict[str, object]] = []
    qc_rows: list[dict[str, object]] = []
    match_rows: list[dict[str, object]] = []

    def add_qc(
        geometry: str,
        field: float,
        ring_order: int,
        quality_flag: str,
        repeat_count_used: int,
        severity: str,
    ) -> None:
        qc_rows.append(
            {
                "geometry": geometry,
                "magnetic_field_mT": float(field),
                "ring_order": int(ring_order),
                "quality_flag": quality_flag,
                "repeat_count_used": int(repeat_count_used),
                "severity": severity,
            }
        )

    meta_groups = metadata_df.groupby(["geometry", "magnetic_field_mT"], sort=True)
    for (geometry, field), meta_group in meta_groups:
        expected_repeats = int(meta_group["image_id"].nunique())
        peaks_group = merged[
            (merged["geometry"] == geometry) & (merged["magnetic_field_mT"] == field)
        ].copy()

        if peaks_group.empty:
            add_qc(
                geometry=geometry,
                field=float(field),
                ring_order=-1,
                quality_flag="no_peaks_in_group",
                repeat_count_used=0,
                severity="error",
            )
            continue

        clusters = _cluster_radii(peaks_group, tolerance_px=config.matching_tolerance_px)
        clusters = [c for c in clusters if not c.empty]
        clusters.sort(key=lambda c: float(c["radius_px"].median()))

        for ring_order, cluster in enumerate(clusters):
            reduced = _reduce_duplicate_repeat_rows(cluster)
            radii = reduced["radius_px"].to_numpy(dtype=float)
            n_used = int(len(radii))

            if n_used < config.min_repeats_for_ring:
                add_qc(
                    geometry=geometry,
                    field=float(field),
                    ring_order=ring_order,
                    quality_flag="insufficient_repeats_for_ring",
                    repeat_count_used=n_used,
                    severity="warning",
                )
                continue

            mean_r = float(np.mean(radii))
            std_r = float(np.std(radii, ddof=1)) if n_used > 1 else 0.0
            sem_r = float(std_r / np.sqrt(n_used)) if n_used > 1 else 0.0
            span_r = float(np.max(radii) - np.min(radii)) if n_used > 0 else 0.0
            mad_r = float(np.mean(np.abs(radii - mean_r))) if n_used > 0 else 0.0
            quality_metric_mean = float(reduced["quality_metric"].mean())
            match_quality = float(1.0 / (1.0 + mad_r))

            agg_rows.append(
                {
                    "geometry": geometry,
                    "magnetic_field_mT": float(field),
                    "ring_order": int(ring_order),
                    "mean_radius_px": mean_r,
                    "std_radius_px": std_r,
                    "sem_radius_px": sem_r,
                    "repeat_count_used": n_used,
                    "expected_repeats": expected_repeats,
                    "missing_repeats": int(max(0, expected_repeats - n_used)),
                    "radius_span_px": span_r,
                    "match_quality": match_quality,
                    "mean_peak_quality_metric": quality_metric_mean,
                }
            )

            for _, row in reduced.iterrows():
                match_rows.append(
                    {
                        "geometry": geometry,
                        "magnetic_field_mT": float(field),
                        "ring_order": int(ring_order),
                        "image_id": row["image_id"],
                        "trial_index": int(row["trial_index"]),
                        "radius_px": float(row["radius_px"]),
                        "quality_metric": float(row["quality_metric"]),
                    }
                )

            ring_flags: list[str] = []
            if n_used == max(0, expected_repeats - 1):
                ring_flags.append("missing_one_repeat")
            if std_r > config.max_repeat_std_px:
                ring_flags.append("large_repeat_spread")
            if span_r > config.max_radius_span_px:
                ring_flags.append("inconsistent_repeat_matching")

            if ring_flags:
                severity = "warning"
                if any(
                    x in {"large_repeat_spread", "inconsistent_repeat_matching"}
                    for x in ring_flags
                ):
                    severity = "error"
                add_qc(
                    geometry=geometry,
                    field=float(field),
                    ring_order=int(ring_order),
                    quality_flag="|".join(ring_flags),
                    repeat_count_used=n_used,
                    severity=severity,
                )

    aggregated_df = pd.DataFrame(agg_rows)
    qc_flags_df = pd.DataFrame(qc_rows)
    matched_df = pd.DataFrame(match_rows)

    if not aggregated_df.empty:
        aggregated_df = aggregated_df.sort_values(
            ["geometry", "magnetic_field_mT", "ring_order"]
        ).reset_index(drop=True)
    if not qc_flags_df.empty:
        qc_flags_df = qc_flags_df.sort_values(
            ["geometry", "magnetic_field_mT", "ring_order"]
        ).reset_index(drop=True)
    if not matched_df.empty:
        matched_df = matched_df.sort_values(
            ["geometry", "magnetic_field_mT", "ring_order", "trial_index"]
        ).reset_index(drop=True)

    return AggregationBundle(
        aggregated_df=aggregated_df,
        qc_flags_df=qc_flags_df,
        matched_peaks_df=matched_df,
    )
