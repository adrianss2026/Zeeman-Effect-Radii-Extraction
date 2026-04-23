from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd

from .aggregation import aggregate_repeat_radii
from .bohr_fit import fit_bohr_magneton_from_stage5
from .centering import CenterDetectionResult, detect_center
from .config import PipelineConfig
from .diagnostics import (
    peaks_to_dataframe,
    save_center_diagnostics,
    save_centers_csv,
    save_stage3_diagnostics,
    save_stage4_group_diagnostics,
    save_stage5_diagnostics,
    save_stage6_fit_diagnostics,
)
from .io import build_image_records, load_images, load_metadata
from .models import LoadedImage
from .peak_detection import detect_ring_peaks
from .physics_features import compute_physics_features
from .preprocessing import preprocess_image
from .qc import QCItem, run_stage1_qc, save_qc_report
from .radial_profile import compute_radial_profile
from .validation_filter import apply_validation_filters, build_component_review_tables


@dataclass(frozen=True)
class Stage1Result:
    metadata_df: pd.DataFrame
    loaded_images: list[LoadedImage]
    qc_items: list[QCItem]
    qc_path: Path
    n_images_loaded: int
    n_transverse: int
    n_longitudinal: int


@dataclass(frozen=True)
class Stage2Result:
    centers_csv: Path
    centers_qc_csv: Path
    diagnostics_root: Path
    center_results: list[CenterDetectionResult]
    n_low_confidence: int
    n_manual_disagreement: int


@dataclass(frozen=True)
class Stage3Result:
    radii_csv: Path
    peak_qc_flags_csv: Path
    diagnostics_root: Path
    n_images_processed: int
    n_images_flagged: int


@dataclass(frozen=True)
class Stage4Result:
    aggregated_radii_csv: Path
    aggregation_qc_flags_csv: Path
    matched_peaks_csv: Path
    diagnostics_root: Path
    group_summary_dir: Path
    n_groups: int
    n_groups_flagged: int


@dataclass(frozen=True)
class Stage5Result:
    r_squared_csv: Path
    d_values_csv: Path
    delta_values_csv: Path
    delta_over_d_csv: Path
    physics_qc_flags_csv: Path
    diagnostics_root: Path
    n_rows_r2: int
    n_rows_ratio: int
    n_qc_flags: int


@dataclass(frozen=True)
class Stage6Result:
    bohr_fit_summary_csv: Path
    per_geometry_fit_csv: Path
    per_geometry_fit_json: Path
    fit_points_csv: Path
    fit_qc_flags_csv: Path
    diagnostics_root: Path
    n_geometries_fit: int
    n_qc_flags: int


@dataclass(frozen=True)
class Stage5ValidationResult:
    kept_stage4_csv: Path
    excluded_stage4_csv: Path
    kept_delta_csv: Path
    excluded_delta_csv: Path
    kept_delta_over_d_csv: Path
    excluded_delta_over_d_csv: Path
    field_summary_csv: Path
    geometry_summary_csv: Path
    field_metrics_csv: Path
    representative_review_csv: Path
    n_stage4_kept: int
    n_stage4_excluded: int
    n_fields_kept: int
    n_fields_total: int


def run_stage1_loading(config: PipelineConfig) -> Stage1Result:
    metadata_df = load_metadata(config)
    records = build_image_records(metadata_df)
    loaded = load_images(config, records)

    qc_items = run_stage1_qc(
        config=config,
        metadata_df=metadata_df,
        loaded_images=loaded,
    )
    qc_path = config.paths.output_root / "results" / "stage1_qc_report.csv"
    save_qc_report(qc_items, qc_path)

    per_geom = metadata_df.groupby("geometry")["image_id"].count().to_dict()
    return Stage1Result(
        metadata_df=metadata_df,
        loaded_images=loaded,
        qc_items=qc_items,
        qc_path=qc_path,
        n_images_loaded=len(loaded),
        n_transverse=int(per_geom.get("transverse", 0)),
        n_longitudinal=int(per_geom.get("longitudinal", 0)),
    )


def run_stage2_centering(config: PipelineConfig, stage1: Stage1Result) -> Stage2Result:
    stage2_root = config.paths.output_root / "stage2"
    diagnostics_root = stage2_root / "diagnostics"
    centers_csv = stage2_root / "centers.csv"
    centers_qc_csv = stage2_root / "centers_qc_flags.csv"

    results: list[CenterDetectionResult] = []

    # Keep geometries separate to avoid accidental cross-geometry mixing.
    for geometry in config.analysis.geometries.keys():
        geom_images = [li for li in stage1.loaded_images if li.record.geometry == geometry]
        for loaded in geom_images:
            pre = preprocess_image(config, loaded)
            center = detect_center(config, loaded.record, pre)
            results.append(center)
            save_center_diagnostics(
                config=config,
                preprocessed=pre,
                result=center,
                output_dir=diagnostics_root / geometry,
            )

    save_centers_csv(results, centers_csv)
    centers_df = pd.read_csv(centers_csv)
    flagged = centers_df[centers_df["quality_flag"] != "ok"].copy()
    flagged.to_csv(centers_qc_csv, index=False)

    n_low_conf = int(centers_df["quality_flag"].str.contains("low_confidence").sum())
    n_disagree = int(
        centers_df["quality_flag"].str.contains("manual_auto_disagreement").sum()
    )

    if config.centering.fail_on_bad_center and not flagged.empty:
        raise RuntimeError(
            "Stage 2 center detection produced flagged images. "
            f"See {centers_qc_csv} and diagnostics in {diagnostics_root}."
        )

    return Stage2Result(
        centers_csv=centers_csv,
        centers_qc_csv=centers_qc_csv,
        diagnostics_root=diagnostics_root,
        center_results=results,
        n_low_confidence=n_low_conf,
        n_manual_disagreement=n_disagree,
    )


def run_stage3_radii(
    config: PipelineConfig,
    stage1: Stage1Result,
    stage2: Stage2Result,
) -> Stage3Result:
    stage3_root = config.paths.output_root / "stage3"
    diagnostics_root = stage3_root / "diagnostics"
    radii_csv = stage3_root / "radii.csv"
    peak_qc_flags_csv = stage3_root / "peak_qc_flags.csv"
    stage3_root.mkdir(parents=True, exist_ok=True)

    center_by_id = {c.image_id: c for c in stage2.center_results}

    radii_tables: list[pd.DataFrame] = []
    qc_rows: list[dict[str, object]] = []

    # Keep geometry pipelines isolated because pixel scales differ (11x vs 13x zoom).
    for geometry in config.analysis.geometries.keys():
        geom_loaded = [li for li in stage1.loaded_images if li.record.geometry == geometry]
        for loaded in geom_loaded:
            center = center_by_id.get(loaded.record.image_id)
            if center is None:
                raise RuntimeError(f"Missing Stage 2 center for image {loaded.record.image_id}")

            pre = preprocess_image(config, loaded)
            local_cx = center.center_x_px - pre.crop_offset_x
            local_cy = center.center_y_px - pre.crop_offset_y

            profile = compute_radial_profile(
                image=pre.image_working,
                center_x_px=local_cx,
                center_y_px=local_cy,
                config=config.radial_profile,
            )
            peak_result = detect_ring_peaks(
                radius_px=profile.radius_px,
                intensity=profile.intensity_mean,
                config=config.peak_detection,
            )

            image_table = peaks_to_dataframe(
                image_id=loaded.record.image_id,
                geometry=geometry,
                center_x=center.center_x_px,
                center_y=center.center_y_px,
                peak_result=peak_result,
            )
            radii_tables.append(image_table)

            image_diag_dir = diagnostics_root / geometry
            save_stage3_diagnostics(
                image_id=loaded.record.image_id,
                geometry=geometry,
                image_gray=pre.image_original_gray,
                center_x_px=center.center_x_px,
                center_y_px=center.center_y_px,
                radius_px=profile.radius_px,
                intensity_raw=profile.intensity_mean,
                peak_result=peak_result,
                output_dir=image_diag_dir,
            )
            image_table.to_csv(
                image_diag_dir / f"{loaded.record.image_id}_peaks.csv",
                index=False,
            )

            if peak_result.quality_flag != "ok":
                qc_rows.append(
                    {
                        "image_id": loaded.record.image_id,
                        "geometry": geometry,
                        "quality_flag": peak_result.quality_flag,
                        "n_peaks": len(peak_result.peaks),
                        "profile_noise_sigma": peak_result.profile_noise_sigma,
                    }
                )

    if radii_tables:
        pd.concat(radii_tables, ignore_index=True).to_csv(radii_csv, index=False)
    else:
        pd.DataFrame(
            columns=[
                "image_id",
                "geometry",
                "center_x_px",
                "center_y_px",
                "peak_index",
                "radius_px",
                "height",
                "prominence",
                "quality_metric",
                "is_outer_peak",
                "image_quality_flag",
                "profile_noise_sigma",
            ]
        ).to_csv(radii_csv, index=False)

    pd.DataFrame(qc_rows).to_csv(peak_qc_flags_csv, index=False)

    if config.peak_detection.fail_on_bad_peaks and qc_rows:
        raise RuntimeError(
            "Stage 3 found flagged peak-extraction results. "
            f"See {peak_qc_flags_csv} and diagnostics in {diagnostics_root}."
        )

    return Stage3Result(
        radii_csv=radii_csv,
        peak_qc_flags_csv=peak_qc_flags_csv,
        diagnostics_root=diagnostics_root,
        n_images_processed=len(stage1.loaded_images),
        n_images_flagged=len(qc_rows),
    )


def run_stage4_aggregation(
    config: PipelineConfig,
    stage1: Stage1Result,
    stage3: Stage3Result,
) -> Stage4Result:
    stage4_root = config.paths.output_root / "stage4"
    diagnostics_root = stage4_root / "diagnostics"
    group_summary_dir = stage4_root / "group_summaries"
    aggregated_radii_csv = stage4_root / "aggregated_radii.csv"
    aggregation_qc_flags_csv = stage4_root / "aggregation_qc_flags.csv"
    matched_peaks_csv = stage4_root / "matched_peaks.csv"
    stage4_root.mkdir(parents=True, exist_ok=True)
    diagnostics_root.mkdir(parents=True, exist_ok=True)
    group_summary_dir.mkdir(parents=True, exist_ok=True)

    radii_df = pd.read_csv(stage3.radii_csv)
    bundle = aggregate_repeat_radii(
        radii_df=radii_df,
        metadata_df=stage1.metadata_df,
        config=config.aggregation,
    )

    bundle.aggregated_df.to_csv(aggregated_radii_csv, index=False)
    bundle.qc_flags_df.to_csv(aggregation_qc_flags_csv, index=False)
    bundle.matched_peaks_df.to_csv(matched_peaks_csv, index=False)

    # Optional one-file-per-group summaries for easy manual inspection.
    if not bundle.aggregated_df.empty:
        for (geometry, field), g in bundle.aggregated_df.groupby(
            ["geometry", "magnetic_field_mT"], sort=True
        ):
            stem = f"{geometry}_B{float(field):.3f}".replace(".", "p")
            g.to_csv(group_summary_dir / f"{stem}_aggregated.csv", index=False)

    # Per-group diagnostics compare matched repeats against aggregate estimate.
    if not bundle.matched_peaks_df.empty:
        grouped_matches = bundle.matched_peaks_df.groupby(
            ["geometry", "magnetic_field_mT"], sort=True
        )
        for (geometry, field), matched_group in grouped_matches:
            aggregated_group = bundle.aggregated_df[
                (bundle.aggregated_df["geometry"] == geometry)
                & (bundle.aggregated_df["magnetic_field_mT"] == field)
            ].copy()
            save_stage4_group_diagnostics(
                geometry=geometry,
                magnetic_field_mT=float(field),
                matched_group_df=matched_group.copy(),
                aggregated_group_df=aggregated_group,
                output_dir=diagnostics_root / geometry,
            )

    n_groups = int(
        stage1.metadata_df.groupby(["geometry", "magnetic_field_mT"]).ngroups
    )
    flagged_groups = 0
    if not bundle.qc_flags_df.empty:
        flagged_groups = int(
            bundle.qc_flags_df[["geometry", "magnetic_field_mT"]]
            .drop_duplicates()
            .shape[0]
        )

    if config.aggregation.fail_on_bad_aggregation and not bundle.qc_flags_df.empty:
        if "severity" in bundle.qc_flags_df.columns:
            fatal_qc = bundle.qc_flags_df[
                bundle.qc_flags_df["severity"].astype(str).str.lower() == "error"
            ]
        else:
            fatal_qc = bundle.qc_flags_df
        if not fatal_qc.empty:
            raise RuntimeError(
                "Stage 4 aggregation produced error-level QC flags. "
                f"See {aggregation_qc_flags_csv} and diagnostics in {diagnostics_root}."
            )

    return Stage4Result(
        aggregated_radii_csv=aggregated_radii_csv,
        aggregation_qc_flags_csv=aggregation_qc_flags_csv,
        matched_peaks_csv=matched_peaks_csv,
        diagnostics_root=diagnostics_root,
        group_summary_dir=group_summary_dir,
        n_groups=n_groups,
        n_groups_flagged=flagged_groups,
    )


def run_stage5_physics_features(
    config: PipelineConfig,
    stage4: Stage4Result,
) -> Stage5Result:
    stage5_root = config.paths.output_root / "stage5"
    diagnostics_root = stage5_root / "diagnostics"
    r_squared_csv = stage5_root / "r_squared.csv"
    d_values_csv = stage5_root / "D_values.csv"
    delta_values_csv = stage5_root / "delta_values.csv"
    delta_over_d_csv = stage5_root / "delta_over_D.csv"
    physics_qc_flags_csv = stage5_root / "physics_qc_flags.csv"
    stage5_root.mkdir(parents=True, exist_ok=True)

    aggregated_df = pd.read_csv(stage4.aggregated_radii_csv)
    bundle = compute_physics_features(
        aggregated_df=aggregated_df,
        config=config.physics_features,
    )

    bundle.r2_df.to_csv(r_squared_csv, index=False)
    bundle.d_df.to_csv(d_values_csv, index=False)
    bundle.delta_df.to_csv(delta_values_csv, index=False)
    bundle.ratio_df.to_csv(delta_over_d_csv, index=False)
    bundle.qc_flags_df.to_csv(physics_qc_flags_csv, index=False)

    save_stage5_diagnostics(
        r2_df=bundle.r2_df,
        d_df=bundle.d_df,
        delta_df=bundle.delta_df,
        ratio_df=bundle.ratio_df,
        output_dir=diagnostics_root,
    )

    if (
        config.physics_features.fail_on_bad_physics_features
        and not bundle.qc_flags_df.empty
    ):
        if "severity" in bundle.qc_flags_df.columns:
            fatal_qc = bundle.qc_flags_df[
                bundle.qc_flags_df["severity"].astype(str).str.lower() == "error"
            ]
        else:
            fatal_qc = bundle.qc_flags_df
        if not fatal_qc.empty:
            raise RuntimeError(
                "Stage 5 generated error-level physics-feature QC flags. "
                f"See {physics_qc_flags_csv} and diagnostics in {diagnostics_root}."
            )

    return Stage5Result(
        r_squared_csv=r_squared_csv,
        d_values_csv=d_values_csv,
        delta_values_csv=delta_values_csv,
        delta_over_d_csv=delta_over_d_csv,
        physics_qc_flags_csv=physics_qc_flags_csv,
        diagnostics_root=diagnostics_root,
        n_rows_r2=len(bundle.r2_df),
        n_rows_ratio=len(bundle.ratio_df),
        n_qc_flags=len(bundle.qc_flags_df),
    )


def run_stage6_bohr_fit(
    config: PipelineConfig,
    stage5: Stage5Result,
) -> Stage6Result:
    stage6_root = config.paths.output_root / "stage6"
    diagnostics_root = stage6_root / "diagnostics"
    bohr_fit_summary_csv = stage6_root / "bohr_fit_summary.csv"
    per_geometry_fit_csv = stage6_root / "per_geometry_fit_results.csv"
    per_geometry_fit_json = stage6_root / "per_geometry_fit_results.json"
    fit_points_csv = stage6_root / "fit_points.csv"
    fit_qc_flags_csv = stage6_root / "fit_qc_flags.csv"
    stage6_root.mkdir(parents=True, exist_ok=True)

    ratio_df = pd.read_csv(stage5.delta_over_d_csv)
    fit_bundle = fit_bohr_magneton_from_stage5(
        stage5_ratio_df=ratio_df,
        config=config.bohr_fit,
    )

    fit_bundle.bohr_summary_df.to_csv(bohr_fit_summary_csv, index=False)
    fit_bundle.per_geometry_fit_df.to_csv(per_geometry_fit_csv, index=False)
    fit_bundle.fit_points_df.to_csv(fit_points_csv, index=False)
    fit_bundle.qc_flags_df.to_csv(fit_qc_flags_csv, index=False)

    if fit_bundle.per_geometry_fit_df.empty:
        per_geometry_fit_json.write_text("[]", encoding="utf-8")
    else:
        per_geometry_fit_json.write_text(
            json.dumps(
                fit_bundle.per_geometry_fit_df.to_dict(orient="records"),
                indent=2,
            ),
            encoding="utf-8",
        )

    save_stage6_fit_diagnostics(
        fit_points_df=fit_bundle.fit_points_df,
        fit_results_df=fit_bundle.per_geometry_fit_df,
        output_dir=diagnostics_root,
    )

    if config.bohr_fit.fail_on_bad_fit and not fit_bundle.qc_flags_df.empty:
        if "severity" in fit_bundle.qc_flags_df.columns:
            fatal_qc = fit_bundle.qc_flags_df[
                fit_bundle.qc_flags_df["severity"].astype(str).str.lower() == "error"
            ]
        else:
            fatal_qc = fit_bundle.qc_flags_df
        if not fatal_qc.empty:
            raise RuntimeError(
                "Stage 6 fit produced error-level QC flags. "
                f"See {fit_qc_flags_csv} and diagnostics in {diagnostics_root}."
            )

    return Stage6Result(
        bohr_fit_summary_csv=bohr_fit_summary_csv,
        per_geometry_fit_csv=per_geometry_fit_csv,
        per_geometry_fit_json=per_geometry_fit_json,
        fit_points_csv=fit_points_csv,
        fit_qc_flags_csv=fit_qc_flags_csv,
        diagnostics_root=diagnostics_root,
        n_geometries_fit=len(fit_bundle.per_geometry_fit_df),
        n_qc_flags=len(fit_bundle.qc_flags_df),
    )


def run_stage5_validation_filter(
    config: PipelineConfig,
    stage4: Stage4Result,
    stage5: Stage5Result,
) -> Stage5ValidationResult:
    stagef_root = config.paths.output_root / "validation_filter"
    kept_stage4_csv = stagef_root / "kept_stage4_rows.csv"
    excluded_stage4_csv = stagef_root / "excluded_stage4_rows.csv"
    kept_delta_csv = stagef_root / "kept_stage5_delta_values.csv"
    excluded_delta_csv = stagef_root / "excluded_stage5_delta_values.csv"
    kept_delta_over_d_csv = stagef_root / "kept_stage5_delta_over_D.csv"
    excluded_delta_over_d_csv = stagef_root / "excluded_stage5_delta_over_D.csv"
    field_summary_csv = stagef_root / "field_validation_summary.csv"
    geometry_summary_csv = stagef_root / "geometry_validation_summary.csv"
    field_metrics_csv = stagef_root / "component_assignment_field_metrics.csv"
    representative_review_csv = stagef_root / "component_assignment_representative_review.csv"
    stagef_root.mkdir(parents=True, exist_ok=True)

    aggregated_df = pd.read_csv(stage4.aggregated_radii_csv)
    aggregation_qc_df = pd.read_csv(stage4.aggregation_qc_flags_csv)
    delta_df = pd.read_csv(stage5.delta_values_csv)
    ratio_df = pd.read_csv(stage5.delta_over_d_csv)
    matched_peaks_df = pd.read_csv(stage4.matched_peaks_csv)

    bundle = apply_validation_filters(
        aggregated_df=aggregated_df,
        aggregation_qc_df=aggregation_qc_df,
        delta_df=delta_df,
        ratio_df=ratio_df,
        filter_cfg=config.validation_filter,
        physics_cfg=config.physics_features,
    )

    bundle.kept_stage4_df.to_csv(kept_stage4_csv, index=False)
    bundle.excluded_stage4_df.to_csv(excluded_stage4_csv, index=False)
    bundle.kept_delta_df.to_csv(kept_delta_csv, index=False)
    bundle.excluded_delta_df.to_csv(excluded_delta_csv, index=False)
    bundle.kept_ratio_df.to_csv(kept_delta_over_d_csv, index=False)
    bundle.excluded_ratio_df.to_csv(excluded_delta_over_d_csv, index=False)
    bundle.field_summary_df.to_csv(field_summary_csv, index=False)
    bundle.geometry_summary_df.to_csv(geometry_summary_csv, index=False)

    review = build_component_review_tables(
        aggregated_df=aggregated_df,
        matched_peaks_df=matched_peaks_df,
        field_summary_df=bundle.field_summary_df,
        multiplet_size=config.physics_features.multiplet_size,
    )
    review.field_metrics_df.to_csv(field_metrics_csv, index=False)
    review.representative_df.to_csv(representative_review_csv, index=False)

    n_fields_total = (
        int(bundle.field_summary_df[["geometry", "magnetic_field_mT"]].drop_duplicates().shape[0])
        if not bundle.field_summary_df.empty
        else 0
    )
    n_fields_kept = (
        int(bundle.field_summary_df[bundle.field_summary_df["field_keep"]].shape[0])
        if not bundle.field_summary_df.empty
        else 0
    )
    return Stage5ValidationResult(
        kept_stage4_csv=kept_stage4_csv,
        excluded_stage4_csv=excluded_stage4_csv,
        kept_delta_csv=kept_delta_csv,
        excluded_delta_csv=excluded_delta_csv,
        kept_delta_over_d_csv=kept_delta_over_d_csv,
        excluded_delta_over_d_csv=excluded_delta_over_d_csv,
        field_summary_csv=field_summary_csv,
        geometry_summary_csv=geometry_summary_csv,
        field_metrics_csv=field_metrics_csv,
        representative_review_csv=representative_review_csv,
        n_stage4_kept=len(bundle.kept_stage4_df),
        n_stage4_excluded=len(bundle.excluded_stage4_df),
        n_fields_kept=n_fields_kept,
        n_fields_total=n_fields_total,
    )
