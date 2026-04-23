from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    raw_image_dir: Path
    metadata_csv: Path
    output_root: Path


@dataclass(frozen=True)
class GeometryConfig:
    optical_zoom: float


@dataclass(frozen=True)
class AnalysisConfig:
    geometries: dict[str, GeometryConfig]
    image_extensions: tuple[str, ...]


@dataclass(frozen=True)
class QualityControlConfig:
    min_image_size_px: int
    enforce_three_repeats_per_field: bool


@dataclass(frozen=True)
class CropConfig:
    enabled: bool
    x_min: int
    x_max: int
    y_min: int
    y_max: int


@dataclass(frozen=True)
class PreprocessingConfig:
    channel_mode: str
    crop: CropConfig
    gaussian_sigma_px: float
    normalize_intensity: bool


@dataclass(frozen=True)
class CenteringConfig:
    search_radius_px: int
    grid_step_px: int
    min_confidence: float
    manual_disagreement_px: float
    fail_on_bad_center: bool
    diagnostic_zoom_half_width_px: int


@dataclass(frozen=True)
class RadialProfileConfig:
    exclude_sectors_deg: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class PeakDetectionConfig:
    smoothing_sigma_px: float
    min_peak_distance_px: int
    min_prominence_abs: float
    min_prominence_snr: float
    min_peaks_per_image: int
    outer_peak_quality_min: float
    weak_peak_quality_min: float
    fail_on_bad_peaks: bool


@dataclass(frozen=True)
class AggregationConfig:
    matching_tolerance_px: float
    min_repeats_for_ring: int
    max_repeat_std_px: float
    max_radius_span_px: float
    fail_on_bad_aggregation: bool


@dataclass(frozen=True)
class PhysicsFeaturesConfig:
    multiplet_size: int
    delta_pair_mode: str
    component_order: tuple[str, ...]
    min_abs_D_px2: float
    uncertainty_blowup_ratio: float
    fail_on_bad_physics_features: bool


@dataclass(frozen=True)
class ValidationFilterConfig:
    min_repeat_count_used: int
    max_radius_span_px: float
    max_sem_radius_px: float
    exclude_rows_with_aggregation_qc: bool
    aggregation_qc_exclude_flags: tuple[str, ...]
    min_valid_delta_pairs_per_field: int
    max_missing_component_pair_fraction: float
    excluded_geometries: tuple[str, ...]


@dataclass(frozen=True)
class BohrFitConfig:
    enabled: bool
    fit_quantity_column: str
    fit_uncertainty_column: str
    min_field_points: int
    use_weighted_fit: bool
    confidence_level: float
    convert_field_mT_to_T: bool
    splitting_interpretation: str
    refractive_index_mu: float
    etalon_thickness_m: float
    planck_constant_J_s: float
    speed_of_light_m_per_s: float
    accepted_muB_J_per_T: float
    max_condition_number: float
    max_relative_slope_uncertainty: float
    max_relative_muB_uncertainty: float
    intercept_sigma_limit: float
    max_reduced_chi2: float
    fail_on_bad_fit: bool


@dataclass(frozen=True)
class PipelineConfig:
    root_dir: Path
    paths: PathsConfig
    analysis: AnalysisConfig
    quality_control: QualityControlConfig
    preprocessing: PreprocessingConfig
    centering: CenteringConfig
    radial_profile: RadialProfileConfig
    peak_detection: PeakDetectionConfig
    aggregation: AggregationConfig
    physics_features: PhysicsFeaturesConfig
    validation_filter: ValidationFilterConfig
    bohr_fit: BohrFitConfig


def _to_abs(root_dir: Path, path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (root_dir / p).resolve()


def load_config(config_path: str | Path) -> PipelineConfig:
    config_path = Path(config_path).resolve()
    root_dir = config_path.parent.parent.resolve()
    with config_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    paths = PathsConfig(
        raw_image_dir=_to_abs(root_dir, raw["paths"]["raw_image_dir"]),
        metadata_csv=_to_abs(root_dir, raw["paths"]["metadata_csv"]),
        output_root=_to_abs(root_dir, raw["paths"]["output_root"]),
    )

    geometries_raw = raw["analysis"]["geometries"]
    geometries = {
        k: GeometryConfig(optical_zoom=float(v["optical_zoom"]))
        for k, v in geometries_raw.items()
    }
    analysis = AnalysisConfig(
        geometries=geometries,
        image_extensions=tuple(ext.lower() for ext in raw["analysis"]["image_extensions"]),
    )

    quality_control = QualityControlConfig(
        min_image_size_px=int(raw["quality_control"]["min_image_size_px"]),
        enforce_three_repeats_per_field=bool(
            raw["quality_control"]["enforce_three_repeats_per_field"]
        ),
    )

    preprocessing_raw = raw.get("preprocessing", {})
    crop_raw = preprocessing_raw.get("crop", {})
    preprocessing = PreprocessingConfig(
        channel_mode=str(preprocessing_raw.get("channel_mode", "grayscale")).lower(),
        crop=CropConfig(
            enabled=bool(crop_raw.get("enabled", False)),
            x_min=int(crop_raw.get("x_min", 0)),
            x_max=int(crop_raw.get("x_max", -1)),
            y_min=int(crop_raw.get("y_min", 0)),
            y_max=int(crop_raw.get("y_max", -1)),
        ),
        gaussian_sigma_px=float(preprocessing_raw.get("gaussian_sigma_px", 1.0)),
        normalize_intensity=bool(preprocessing_raw.get("normalize_intensity", True)),
    )

    centering_raw = raw.get("centering", {})
    centering = CenteringConfig(
        search_radius_px=int(centering_raw.get("search_radius_px", 20)),
        grid_step_px=int(centering_raw.get("grid_step_px", 2)),
        min_confidence=float(centering_raw.get("min_confidence", 0.55)),
        manual_disagreement_px=float(centering_raw.get("manual_disagreement_px", 8.0)),
        fail_on_bad_center=bool(centering_raw.get("fail_on_bad_center", True)),
        diagnostic_zoom_half_width_px=int(
            centering_raw.get("diagnostic_zoom_half_width_px", 80)
        ),
    )

    radial_raw = raw.get("radial_profile", {})
    exclude_raw = radial_raw.get("exclude_sectors_deg", [])
    exclude_sectors: list[tuple[float, float]] = []
    for item in exclude_raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(
                "radial_profile.exclude_sectors_deg entries must be [start_deg, end_deg]."
            )
        exclude_sectors.append((float(item[0]), float(item[1])))
    radial_profile = RadialProfileConfig(
        exclude_sectors_deg=tuple(exclude_sectors),
    )

    peak_raw = raw.get("peak_detection", {})
    peak_detection = PeakDetectionConfig(
        smoothing_sigma_px=float(peak_raw.get("smoothing_sigma_px", 1.4)),
        min_peak_distance_px=int(peak_raw.get("min_peak_distance_px", 5)),
        min_prominence_abs=float(peak_raw.get("min_prominence_abs", 0.008)),
        min_prominence_snr=float(peak_raw.get("min_prominence_snr", 2.5)),
        min_peaks_per_image=int(peak_raw.get("min_peaks_per_image", 4)),
        outer_peak_quality_min=float(peak_raw.get("outer_peak_quality_min", 1.2)),
        weak_peak_quality_min=float(peak_raw.get("weak_peak_quality_min", 1.0)),
        fail_on_bad_peaks=bool(peak_raw.get("fail_on_bad_peaks", True)),
    )

    agg_raw = raw.get("aggregation", {})
    aggregation = AggregationConfig(
        matching_tolerance_px=float(agg_raw.get("matching_tolerance_px", 3.0)),
        min_repeats_for_ring=int(agg_raw.get("min_repeats_for_ring", 2)),
        max_repeat_std_px=float(agg_raw.get("max_repeat_std_px", 2.0)),
        max_radius_span_px=float(agg_raw.get("max_radius_span_px", 5.0)),
        fail_on_bad_aggregation=bool(agg_raw.get("fail_on_bad_aggregation", True)),
    )

    physics_raw = raw.get("physics_features", {})
    component_order = tuple(
        str(x) for x in physics_raw.get("component_order", ["sigma_minus", "pi", "sigma_plus"])
    )
    physics_features = PhysicsFeaturesConfig(
        multiplet_size=int(physics_raw.get("multiplet_size", 3)),
        delta_pair_mode=str(physics_raw.get("delta_pair_mode", "outer_sigma_sigma")),
        component_order=component_order,
        min_abs_D_px2=float(physics_raw.get("min_abs_D_px2", 1e-6)),
        uncertainty_blowup_ratio=float(physics_raw.get("uncertainty_blowup_ratio", 1.0)),
        fail_on_bad_physics_features=bool(
            physics_raw.get("fail_on_bad_physics_features", True)
        ),
    )

    vf_raw = raw.get("validation_filter", {})
    validation_filter = ValidationFilterConfig(
        min_repeat_count_used=int(vf_raw.get("min_repeat_count_used", 2)),
        max_radius_span_px=float(vf_raw.get("max_radius_span_px", 6.0)),
        max_sem_radius_px=float(vf_raw.get("max_sem_radius_px", 2.0)),
        exclude_rows_with_aggregation_qc=bool(
            vf_raw.get("exclude_rows_with_aggregation_qc", True)
        ),
        aggregation_qc_exclude_flags=tuple(
            str(x)
            for x in vf_raw.get(
                "aggregation_qc_exclude_flags",
                [
                    "large_repeat_spread",
                    "inconsistent_repeat_matching",
                    "insufficient_repeats_for_ring",
                ],
            )
        ),
        min_valid_delta_pairs_per_field=int(
            vf_raw.get("min_valid_delta_pairs_per_field", 2)
        ),
        max_missing_component_pair_fraction=float(
            vf_raw.get("max_missing_component_pair_fraction", 0.6)
        ),
        excluded_geometries=tuple(
            str(x).lower() for x in vf_raw.get("excluded_geometries", [])
        ),
    )

    fit_raw = raw.get("bohr_fit", {})
    bohr_fit = BohrFitConfig(
        enabled=bool(fit_raw.get("enabled", False)),
        fit_quantity_column=str(fit_raw.get("fit_quantity_column", "delta_over_D")),
        fit_uncertainty_column=str(
            fit_raw.get("fit_uncertainty_column", "sem_delta_over_D")
        ),
        min_field_points=int(fit_raw.get("min_field_points", 4)),
        use_weighted_fit=bool(fit_raw.get("use_weighted_fit", True)),
        confidence_level=float(fit_raw.get("confidence_level", 0.95)),
        convert_field_mT_to_T=bool(fit_raw.get("convert_field_mT_to_T", True)),
        splitting_interpretation=str(
            fit_raw.get("splitting_interpretation", "adjacent_sigma_pi")
        ),
        refractive_index_mu=float(fit_raw.get("refractive_index_mu", 1.453)),
        etalon_thickness_m=float(fit_raw.get("etalon_thickness_m", 0.003)),
        planck_constant_J_s=float(fit_raw.get("planck_constant_J_s", 6.62607015e-34)),
        speed_of_light_m_per_s=float(
            fit_raw.get("speed_of_light_m_per_s", 299792458.0)
        ),
        accepted_muB_J_per_T=float(
            fit_raw.get("accepted_muB_J_per_T", 9.2740100783e-24)
        ),
        max_condition_number=float(fit_raw.get("max_condition_number", 1e10)),
        max_relative_slope_uncertainty=float(
            fit_raw.get("max_relative_slope_uncertainty", 1.0)
        ),
        max_relative_muB_uncertainty=float(
            fit_raw.get("max_relative_muB_uncertainty", 1.0)
        ),
        intercept_sigma_limit=float(fit_raw.get("intercept_sigma_limit", 5.0)),
        max_reduced_chi2=float(fit_raw.get("max_reduced_chi2", 10.0)),
        fail_on_bad_fit=bool(fit_raw.get("fail_on_bad_fit", True)),
    )
    if bohr_fit.splitting_interpretation not in {
        "adjacent_sigma_pi",
        "outer_sigma_sigma",
    }:
        raise ValueError(
            "bohr_fit.splitting_interpretation must be "
            "'adjacent_sigma_pi' or 'outer_sigma_sigma'."
        )
    if physics_features.multiplet_size < 2:
        raise ValueError("physics_features.multiplet_size must be >= 2")
    if physics_features.delta_pair_mode not in {
        "adjacent_sigma_pi",
        "outer_sigma_sigma",
    }:
        raise ValueError(
            "physics_features.delta_pair_mode must be "
            "'adjacent_sigma_pi' or 'outer_sigma_sigma'."
        )
    if len(physics_features.component_order) != physics_features.multiplet_size:
        raise ValueError(
            "physics_features.component_order length must equal multiplet_size."
        )

    return PipelineConfig(
        root_dir=root_dir,
        paths=paths,
        analysis=analysis,
        quality_control=quality_control,
        preprocessing=preprocessing,
        centering=centering,
        radial_profile=radial_profile,
        peak_detection=peak_detection,
        aggregation=aggregation,
        physics_features=physics_features,
        validation_filter=validation_filter,
        bohr_fit=bohr_fit,
    )
