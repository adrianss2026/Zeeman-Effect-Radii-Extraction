from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PhysicsFeaturesConfig, ValidationFilterConfig


@dataclass(frozen=True)
class ValidationFilterBundle:
    kept_stage4_df: pd.DataFrame
    excluded_stage4_df: pd.DataFrame
    kept_delta_df: pd.DataFrame
    excluded_delta_df: pd.DataFrame
    kept_ratio_df: pd.DataFrame
    excluded_ratio_df: pd.DataFrame
    field_summary_df: pd.DataFrame
    geometry_summary_df: pd.DataFrame


@dataclass(frozen=True)
class ComponentReviewBundle:
    field_metrics_df: pd.DataFrame
    representative_df: pd.DataFrame


def _join_reasons(items: list[str]) -> str:
    unique = [x for x in dict.fromkeys(items) if x]
    return "|".join(unique)


def _component_pair_count_per_block(physics_cfg: PhysicsFeaturesConfig) -> int:
    if physics_cfg.delta_pair_mode == "adjacent_sigma_pi":
        return 2
    return 1


def apply_validation_filters(
    aggregated_df: pd.DataFrame,
    aggregation_qc_df: pd.DataFrame,
    delta_df: pd.DataFrame,
    ratio_df: pd.DataFrame,
    filter_cfg: ValidationFilterConfig,
    physics_cfg: PhysicsFeaturesConfig,
) -> ValidationFilterBundle:
    req_agg = {
        "geometry",
        "magnetic_field_mT",
        "ring_order",
        "repeat_count_used",
        "radius_span_px",
        "sem_radius_px",
    }
    miss_agg = req_agg - set(aggregated_df.columns)
    if miss_agg:
        raise ValueError(f"aggregated_df missing columns: {sorted(miss_agg)}")

    work = aggregated_df.copy()
    work["geometry"] = work["geometry"].astype(str).str.lower()
    work["exclude_reasons"] = [[] for _ in range(len(work))]

    if filter_cfg.excluded_geometries:
        bad_geom = work["geometry"].isin(set(filter_cfg.excluded_geometries))
        for idx in work.index[bad_geom]:
            work.at[idx, "exclude_reasons"] = work.at[idx, "exclude_reasons"] + [
                "excluded_geometry"
            ]

    low_repeat = work["repeat_count_used"] < filter_cfg.min_repeat_count_used
    for idx in work.index[low_repeat]:
        work.at[idx, "exclude_reasons"] = work.at[idx, "exclude_reasons"] + [
            "repeat_count_below_threshold"
        ]

    large_span = work["radius_span_px"] > filter_cfg.max_radius_span_px
    for idx in work.index[large_span]:
        work.at[idx, "exclude_reasons"] = work.at[idx, "exclude_reasons"] + [
            "radius_span_above_threshold"
        ]

    large_sem = work["sem_radius_px"] > filter_cfg.max_sem_radius_px
    for idx in work.index[large_sem]:
        work.at[idx, "exclude_reasons"] = work.at[idx, "exclude_reasons"] + [
            "sem_radius_above_threshold"
        ]

    if filter_cfg.exclude_rows_with_aggregation_qc and not aggregation_qc_df.empty:
        qc = aggregation_qc_df.copy()
        qc["geometry"] = qc["geometry"].astype(str).str.lower()
        allowed_flags = set(filter_cfg.aggregation_qc_exclude_flags)
        for _, row in qc.iterrows():
            flags = [x.strip() for x in str(row["quality_flag"]).split("|")]
            if not any(f in allowed_flags for f in flags):
                continue
            mask = (
                (work["geometry"] == row["geometry"])
                & (work["magnetic_field_mT"] == row["magnetic_field_mT"])
                & (work["ring_order"] == row["ring_order"])
            )
            for idx in work.index[mask]:
                work.at[idx, "exclude_reasons"] = work.at[idx, "exclude_reasons"] + [
                    "aggregation_qc_flagged"
                ]

    # Field-level component-pair completeness checks.
    field_rows: list[dict[str, object]] = []
    pair_per_block = _component_pair_count_per_block(physics_cfg)
    field_exclusions: set[tuple[str, float]] = set()
    for (geometry, field), sub in work.groupby(["geometry", "magnetic_field_mT"], sort=True):
        if sub.empty:
            continue
        max_order = int(sub["ring_order"].max())
        n_blocks = int(np.floor(max_order / physics_cfg.multiplet_size) + 1)
        expected_pairs = max(0, n_blocks * pair_per_block)

        delta_sub = delta_df[
            (delta_df["geometry"].astype(str).str.lower() == geometry)
            & (delta_df["magnetic_field_mT"] == field)
        ]
        valid_pairs = int(len(delta_sub))
        missing_fraction = (
            float(max(0, expected_pairs - valid_pairs) / expected_pairs)
            if expected_pairs > 0
            else 1.0
        )
        reason_items: list[str] = []
        if valid_pairs < filter_cfg.min_valid_delta_pairs_per_field:
            reason_items.append("too_few_valid_delta_pairs")
        if missing_fraction > filter_cfg.max_missing_component_pair_fraction:
            reason_items.append("missing_component_pairs_too_high")

        keep_field = len(reason_items) == 0
        if not keep_field:
            field_exclusions.add((geometry, float(field)))
        field_rows.append(
            {
                "geometry": geometry,
                "magnetic_field_mT": float(field),
                "expected_component_pairs": expected_pairs,
                "valid_component_pairs": valid_pairs,
                "missing_component_pair_fraction": missing_fraction,
                "field_keep": keep_field,
                "field_exclusion_reasons": _join_reasons(reason_items),
            }
        )

    for idx, row in work.iterrows():
        key = (row["geometry"], float(row["magnetic_field_mT"]))
        if key in field_exclusions:
            work.at[idx, "exclude_reasons"] = work.at[idx, "exclude_reasons"] + [
                "field_component_pair_failure"
            ]

    work["exclude_reason"] = work["exclude_reasons"].apply(_join_reasons)
    work["keep"] = work["exclude_reason"] == ""

    kept_stage4 = work[work["keep"]].drop(columns=["exclude_reasons", "keep"]).copy()
    excluded_stage4 = work[~work["keep"]].drop(columns=["exclude_reasons", "keep"]).copy()

    def split_stage5(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        if df.empty:
            out_cols = list(df.columns) + ["keep", "exclude_reason"]
            return (
                pd.DataFrame(columns=out_cols),
                pd.DataFrame(columns=out_cols),
            )
        x = df.copy()
        x["geometry"] = x["geometry"].astype(str).str.lower()
        x["exclude_reason"] = ""
        for idx, row in x.iterrows():
            key = (row["geometry"], float(row["magnetic_field_mT"]))
            if key in field_exclusions:
                x.at[idx, "exclude_reason"] = "field_component_pair_failure"
                continue
            ring_low = int(row["ring_order_low"]) if "ring_order_low" in x.columns else None
            if ring_low is not None:
                stage4_match = kept_stage4[
                    (kept_stage4["geometry"] == row["geometry"])
                    & (kept_stage4["magnetic_field_mT"] == row["magnetic_field_mT"])
                    & (kept_stage4["ring_order"] == ring_low)
                ]
                if stage4_match.empty:
                    x.at[idx, "exclude_reason"] = "source_ring_not_kept"
        x["keep"] = x["exclude_reason"] == ""
        return x[x["keep"]].copy(), x[~x["keep"]].copy()

    kept_delta, excluded_delta = split_stage5(delta_df)
    kept_ratio, excluded_ratio = split_stage5(ratio_df)

    field_summary_df = pd.DataFrame(field_rows)
    if not field_summary_df.empty:
        field_summary_df = field_summary_df.sort_values(
            ["geometry", "magnetic_field_mT"]
        ).reset_index(drop=True)

    geom_rows: list[dict[str, object]] = []
    for geometry in sorted(work["geometry"].unique()):
        total_rows = int((work["geometry"] == geometry).sum())
        kept_rows = int(((work["geometry"] == geometry) & (work["exclude_reason"] == "")).sum())
        excluded_rows = total_rows - kept_rows
        total_fields = int(
            work.loc[work["geometry"] == geometry, "magnetic_field_mT"].nunique()
        )
        kept_fields = int(
            field_summary_df.loc[
                (field_summary_df["geometry"] == geometry)
                & (field_summary_df["field_keep"] == True),  # noqa: E712
                "magnetic_field_mT",
            ].nunique()
        ) if not field_summary_df.empty else 0
        geom_rows.append(
            {
                "geometry": geometry,
                "total_stage4_rows": total_rows,
                "kept_stage4_rows": kept_rows,
                "excluded_stage4_rows": excluded_rows,
                "total_fields": total_fields,
                "kept_fields": kept_fields,
                "geometry_usable": bool(kept_fields >= 4),
            }
        )
    geometry_summary_df = pd.DataFrame(geom_rows)
    if not geometry_summary_df.empty:
        geometry_summary_df = geometry_summary_df.sort_values("geometry").reset_index(drop=True)

    return ValidationFilterBundle(
        kept_stage4_df=kept_stage4,
        excluded_stage4_df=excluded_stage4,
        kept_delta_df=kept_delta,
        excluded_delta_df=excluded_delta,
        kept_ratio_df=kept_ratio,
        excluded_ratio_df=excluded_ratio,
        field_summary_df=field_summary_df,
        geometry_summary_df=geometry_summary_df,
    )


def build_component_review_tables(
    aggregated_df: pd.DataFrame,
    matched_peaks_df: pd.DataFrame,
    field_summary_df: pd.DataFrame,
    multiplet_size: int,
) -> ComponentReviewBundle:
    rows: list[dict[str, object]] = []
    agg = aggregated_df.copy()
    agg["geometry"] = agg["geometry"].astype(str).str.lower()
    mat = matched_peaks_df.copy()
    if not mat.empty:
        mat["geometry"] = mat["geometry"].astype(str).str.lower()

    for (geometry, field), g in agg.groupby(["geometry", "magnetic_field_mT"], sort=True):
        g = g.sort_values("ring_order").copy()
        if g.empty:
            continue
        g["order_block"] = (g["ring_order"] // multiplet_size).astype(int)
        g["component_index"] = (g["ring_order"] % multiplet_size).astype(int)

        triplet_blocks = []
        for block, b in g.groupby("order_block"):
            if len(b) < multiplet_size:
                continue
            b = b.sort_values("component_index")
            if list(b["component_index"].values[:3]) == [0, 1, 2]:
                r = b["mean_radius_px"].values[:3]
                triplet_blocks.append(
                    {
                        "block": int(block),
                        "is_monotonic": bool(r[0] < r[1] < r[2]),
                        "cross_jump_01": float(r[1] - r[0]),
                        "cross_jump_12": float(r[2] - r[1]),
                    }
                )

        n_triplets = len(triplet_blocks)
        monotonic_fraction = (
            float(sum(1 for t in triplet_blocks if t["is_monotonic"]) / n_triplets)
            if n_triplets > 0
            else np.nan
        )
        cross_jumps = [t["cross_jump_01"] for t in triplet_blocks] + [
            t["cross_jump_12"] for t in triplet_blocks
        ]
        median_cross_jump = float(np.median(cross_jumps)) if cross_jumps else np.nan

        same_steps: list[float] = []
        for comp in [0, 1, 2]:
            c = g[g["component_index"] == comp].sort_values("order_block")
            if len(c) < 2:
                continue
            vals = c["mean_radius_px"].to_numpy()
            same_steps.extend(np.diff(vals).tolist())
        median_same_step = float(np.median(same_steps)) if same_steps else np.nan
        same_to_cross_ratio = (
            float(median_same_step / median_cross_jump)
            if np.isfinite(median_same_step)
            and np.isfinite(median_cross_jump)
            and abs(median_cross_jump) > 1e-12
            else np.nan
        )
        same_step_cv = (
            float(np.std(same_steps, ddof=0) / np.mean(np.abs(same_steps)))
            if same_steps and np.mean(np.abs(same_steps)) > 1e-12
            else np.nan
        )
        cross_jump_cv = (
            float(np.std(cross_jumps, ddof=0) / np.mean(np.abs(cross_jumps)))
            if cross_jumps and np.mean(np.abs(cross_jumps)) > 1e-12
            else np.nan
        )

        mg = mat[
            (mat["geometry"] == geometry)
            & (mat["magnetic_field_mT"] == field)
        ] if not mat.empty else pd.DataFrame()
        ring_repeat_counts = (
            mg.groupby("ring_order")["image_id"].nunique() if not mg.empty else pd.Series(dtype=float)
        )
        repeat_complete_fraction = (
            float((ring_repeat_counts >= 3).sum() / len(ring_repeat_counts))
            if len(ring_repeat_counts) > 0
            else np.nan
        )

        fs = field_summary_df[
            (field_summary_df["geometry"] == geometry)
            & (field_summary_df["magnetic_field_mT"] == field)
        ]
        field_keep = bool(fs["field_keep"].iloc[0]) if not fs.empty else False
        field_reason = (
            str(fs["field_exclusion_reasons"].iloc[0])
            if not fs.empty and "field_exclusion_reasons" in fs.columns
            else ""
        )

        rows.append(
            {
                "geometry": geometry,
                "magnetic_field_mT": float(field),
                "n_ring_rows": int(len(g)),
                "n_triplet_blocks_detected": int(n_triplets),
                "triplet_monotonic_fraction": monotonic_fraction,
                "median_cross_component_jump_px": median_cross_jump,
                "median_same_component_next_order_step_px": median_same_step,
                "same_to_cross_step_ratio": same_to_cross_ratio,
                "same_component_step_cv": same_step_cv,
                "cross_component_jump_cv": cross_jump_cv,
                "repeat_complete_fraction": repeat_complete_fraction,
                "field_keep": field_keep,
                "field_exclusion_reasons": field_reason,
            }
        )

    field_metrics_df = pd.DataFrame(rows).sort_values(
        ["geometry", "magnetic_field_mT"]
    ).reset_index(drop=True)

    rep_rows: list[dict[str, object]] = []
    for geometry, sub in field_metrics_df.groupby("geometry", sort=True):
        sub = sub.sort_values("magnetic_field_mT").reset_index(drop=True)
        if sub.empty:
            continue
        idx_low = 0
        idx_mid = len(sub) // 2
        idx_high = len(sub) - 1
        picks = [("low", idx_low), ("medium", idx_mid), ("high", idx_high)]
        for level, idx in picks:
            row = sub.iloc[idx]
            field = float(row["magnetic_field_mT"])
            images = []
            if not mat.empty:
                images = sorted(
                    mat[
                        (mat["geometry"] == geometry)
                        & (mat["magnetic_field_mT"] == field)
                    ]["image_id"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            rep_rows.append(
                {
                    "geometry": geometry,
                    "review_level": level,
                    "magnetic_field_mT": field,
                    "field_keep": bool(row["field_keep"]),
                    "n_triplet_blocks_detected": int(row["n_triplet_blocks_detected"]),
                    "triplet_monotonic_fraction": row["triplet_monotonic_fraction"],
                    "same_to_cross_step_ratio": row["same_to_cross_step_ratio"],
                    "same_component_step_cv": row["same_component_step_cv"],
                    "cross_component_jump_cv": row["cross_component_jump_cv"],
                    "repeat_complete_fraction": row["repeat_complete_fraction"],
                    "group_summary_csv": f"outputs/stage4/group_summaries/{geometry}_B{field:.3f}".replace(".", "p") + "_aggregated.csv",
                    "stage3_peak_csvs": "|".join(
                        [f"outputs/stage3/diagnostics/{geometry}/{img}_peaks.csv" for img in images]
                    ),
                    "field_exclusion_reasons": row["field_exclusion_reasons"],
                }
            )

    representative_df = pd.DataFrame(rep_rows).sort_values(
        ["geometry", "review_level"]
    ).reset_index(drop=True)
    return ComponentReviewBundle(
        field_metrics_df=field_metrics_df,
        representative_df=representative_df,
    )
