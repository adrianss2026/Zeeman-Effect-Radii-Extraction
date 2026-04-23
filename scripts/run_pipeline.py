from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zeeman_fp.config import load_config
from zeeman_fp.pipeline import (
    run_stage1_loading,
    run_stage2_centering,
    run_stage3_radii,
    run_stage4_aggregation,
    run_stage5_physics_features,
    run_stage5_validation_filter,
    run_stage6_bohr_fit,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zeeman FP analysis pipeline")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    stage1 = run_stage1_loading(config)

    print("Stage 1 complete: metadata + image loading + QC.")
    print(f"Loaded images: {stage1.n_images_loaded}")
    print(
        f"Geometry counts: transverse={stage1.n_transverse}, "
        f"longitudinal={stage1.n_longitudinal}"
    )
    print(f"QC issues: {len(stage1.qc_items)}")
    print(f"QC report: {stage1.qc_path}")

    stage2 = run_stage2_centering(config, stage1)
    print("Stage 2 complete: preprocessing + center detection + diagnostics.")
    print(f"Centers CSV: {stage2.centers_csv}")
    print(f"Center QC CSV: {stage2.centers_qc_csv}")
    print(f"Center diagnostics root: {stage2.diagnostics_root}")
    print(
        f"Center flags: low_confidence={stage2.n_low_confidence}, "
        f"manual_disagreement={stage2.n_manual_disagreement}"
    )

    stage3 = run_stage3_radii(config, stage1, stage2)
    print("Stage 3 complete: radial profile + ring peak extraction + diagnostics.")
    print(f"Radii CSV: {stage3.radii_csv}")
    print(f"Peak QC CSV: {stage3.peak_qc_flags_csv}")
    print(f"Stage 3 diagnostics root: {stage3.diagnostics_root}")
    print(
        f"Stage 3 image count: processed={stage3.n_images_processed}, "
        f"flagged={stage3.n_images_flagged}"
    )

    stage4 = run_stage4_aggregation(config, stage1, stage3)
    print("Stage 4 complete: repeat-level radii aggregation + uncertainty outputs.")
    print(f"Aggregated radii CSV: {stage4.aggregated_radii_csv}")
    print(f"Aggregation QC CSV: {stage4.aggregation_qc_flags_csv}")
    print(f"Matched peaks CSV: {stage4.matched_peaks_csv}")
    print(f"Stage 4 diagnostics root: {stage4.diagnostics_root}")
    print(f"Group summaries: {stage4.group_summary_dir}")
    print(
        f"Stage 4 groups: total={stage4.n_groups}, "
        f"flagged={stage4.n_groups_flagged}"
    )

    stage5 = run_stage5_physics_features(config, stage4)
    print("Stage 5 complete: physics features (r^2, D, delta, delta/D) + QC.")
    print(f"r^2 CSV: {stage5.r_squared_csv}")
    print(f"D CSV: {stage5.d_values_csv}")
    print(f"delta CSV: {stage5.delta_values_csv}")
    print(f"delta/D CSV: {stage5.delta_over_d_csv}")
    print(f"Physics QC CSV: {stage5.physics_qc_flags_csv}")
    print(f"Stage 5 diagnostics root: {stage5.diagnostics_root}")
    print(
        f"Stage 5 rows: r2={stage5.n_rows_r2}, "
        f"ratio={stage5.n_rows_ratio}, qc_flags={stage5.n_qc_flags}"
    )

    stage5f = run_stage5_validation_filter(config, stage4, stage5)
    print("Validation filter complete: strict keep/exclude tables generated.")
    print(f"Kept Stage 4 rows: {stage5f.kept_stage4_csv}")
    print(f"Excluded Stage 4 rows: {stage5f.excluded_stage4_csv}")
    print(f"Kept Stage 5 delta rows: {stage5f.kept_delta_csv}")
    print(f"Excluded Stage 5 delta rows: {stage5f.excluded_delta_csv}")
    print(f"Kept Stage 5 delta/D rows: {stage5f.kept_delta_over_d_csv}")
    print(f"Excluded Stage 5 delta/D rows: {stage5f.excluded_delta_over_d_csv}")
    print(f"Field validation summary: {stage5f.field_summary_csv}")
    print(f"Geometry validation summary: {stage5f.geometry_summary_csv}")
    print(f"Component assignment metrics: {stage5f.field_metrics_csv}")
    print(f"Representative review checklist: {stage5f.representative_review_csv}")
    print(
        f"Validation counts: stage4_kept={stage5f.n_stage4_kept}, "
        f"stage4_excluded={stage5f.n_stage4_excluded}, "
        f"fields_kept={stage5f.n_fields_kept}/{stage5f.n_fields_total}"
    )

    if config.bohr_fit.enabled:
        stage6 = run_stage6_bohr_fit(config, stage5)
        print("Stage 6 complete: Bohr magneton fit + diagnostics.")
        print(f"Bohr fit summary CSV: {stage6.bohr_fit_summary_csv}")
        print(f"Per-geometry fit CSV: {stage6.per_geometry_fit_csv}")
        print(f"Per-geometry fit JSON: {stage6.per_geometry_fit_json}")
        print(f"Fit points CSV: {stage6.fit_points_csv}")
        print(f"Fit QC flags CSV: {stage6.fit_qc_flags_csv}")
        print(f"Stage 6 diagnostics root: {stage6.diagnostics_root}")
        print(
            f"Stage 6 results: geometries_fit={stage6.n_geometries_fit}, "
            f"qc_flags={stage6.n_qc_flags}"
        )
    else:
        print("Stage 6 skipped: bohr_fit.enabled=false (validate Stage 5 first).")


if __name__ == "__main__":
    main()
