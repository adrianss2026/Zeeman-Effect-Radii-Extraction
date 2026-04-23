from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .centering import CenterDetectionResult
from .config import PipelineConfig
from .peak_detection import PeakDetectionResult
from .preprocessing import PreprocessedImage


def centers_to_dataframe(results: list[CenterDetectionResult]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "image_id": r.image_id,
                "geometry": r.geometry,
                "center_x_px": r.center_x_px,
                "center_y_px": r.center_y_px,
                "center_source": r.center_source,
                "auto_center_x_px": r.auto_center_x_px,
                "auto_center_y_px": r.auto_center_y_px,
                "initial_center_x_px": r.initial_center_x_px,
                "initial_center_y_px": r.initial_center_y_px,
                "confidence": r.confidence,
                "quality_flag": r.quality_flag,
                "manual_auto_distance_px": r.manual_auto_distance_px,
            }
            for r in results
        ]
    )


def save_centers_csv(results: list[CenterDetectionResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    centers_to_dataframe(results).to_csv(path, index=False)


def save_center_diagnostics(
    config: PipelineConfig,
    preprocessed: PreprocessedImage,
    result: CenterDetectionResult,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    image = preprocessed.image_original_gray

    # Full image with final center marker.
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image, cmap="gray")
    ax.scatter([result.center_x_px], [result.center_y_px], s=80, c="red", marker="+")
    ax.set_title(
        f"{result.image_id} | {result.geometry} | {result.center_source} | "
        f"conf={result.confidence:.3f}"
    )
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_dir / f"{result.image_id}_center_on_image.png", dpi=170)
    plt.close(fig)

    # Zoom near final center.
    half = max(10, config.centering.diagnostic_zoom_half_width_px)
    h, w = image.shape
    x0 = int(max(0, result.center_x_px - half))
    x1 = int(min(w, result.center_x_px + half))
    y0 = int(max(0, result.center_y_px - half))
    y1 = int(min(h, result.center_y_px + half))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image[y0:y1, x0:x1], cmap="gray", extent=[x0, x1, y1, y0])
    ax.scatter([result.center_x_px], [result.center_y_px], s=80, c="lime", marker="+")
    ax.set_title(f"{result.image_id} center zoom")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_dir / f"{result.image_id}_center_zoom.png", dpi=170)
    plt.close(fig)

    # Search score map around automatic center search region.
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(
        result.search_scores,
        cmap="viridis",
        extent=[
            float(np.min(result.search_x)),
            float(np.max(result.search_x)),
            float(np.max(result.search_y)),
            float(np.min(result.search_y)),
        ],
        aspect="auto",
    )
    ax.scatter([result.auto_center_x_px], [result.auto_center_y_px], c="red", s=50)
    ax.scatter([result.initial_center_x_px], [result.initial_center_y_px], c="white", s=35)
    ax.set_title(f"{result.image_id} center-search score")
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")
    fig.colorbar(im, ax=ax, label="radial-sharpness score")
    fig.tight_layout()
    fig.savefig(output_dir / f"{result.image_id}_center_search_map.png", dpi=170)
    plt.close(fig)


def peaks_to_dataframe(
    image_id: str,
    geometry: str,
    center_x: float,
    center_y: float,
    peak_result: PeakDetectionResult,
) -> pd.DataFrame:
    rows = [
            {
                "image_id": image_id,
                "geometry": geometry,
                "center_x_px": center_x,
                "center_y_px": center_y,
                "peak_index": p.peak_index,
                "radius_px": p.radius_px,
                "height": p.height,
                "prominence": p.prominence,
                "quality_metric": p.quality_metric,
                "is_outer_peak": p.is_outer_peak,
                "image_quality_flag": peak_result.quality_flag,
                "profile_noise_sigma": peak_result.profile_noise_sigma,
            }
            for p in peak_result.peaks
    ]
    return pd.DataFrame(
        rows,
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
        ],
    )


def save_stage3_diagnostics(
    image_id: str,
    geometry: str,
    image_gray: np.ndarray,
    center_x_px: float,
    center_y_px: float,
    radius_px: np.ndarray,
    intensity_raw: np.ndarray,
    peak_result: PeakDetectionResult,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Radial profile with labeled peaks.
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(radius_px, intensity_raw, color="steelblue", lw=1.2, label="I(r) raw")
    ax.plot(radius_px, peak_result.profile_smooth, color="darkorange", lw=1.2, label="I(r) smooth")
    for p in peak_result.peaks:
        ax.axvline(p.radius_px, color="crimson", lw=0.8, alpha=0.8)
        ax.text(
            p.radius_px,
            p.height,
            f"{p.peak_index}:{p.radius_px:.2f}",
            fontsize=7,
            rotation=90,
            va="bottom",
            ha="center",
        )
    ax.set_xlabel("radius [px]")
    ax.set_ylabel("intensity [a.u.]")
    ax.set_title(f"{image_id} | {geometry} | peaks={len(peak_result.peaks)} | {peak_result.quality_flag}")
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / f"{image_id}_radial_profile_peaks.png", dpi=170)
    plt.close(fig)

    # Image with detected ring radii overlay.
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image_gray, cmap="gray")
    ax.scatter([center_x_px], [center_y_px], s=70, c="lime", marker="+")
    for p in peak_result.peaks:
        circ = plt.Circle(
            (center_x_px, center_y_px),
            p.radius_px,
            fill=False,
            color="red" if p.is_outer_peak else "cyan",
            linewidth=0.9,
            alpha=0.8,
        )
        ax.add_patch(circ)
    ax.set_title(f"{image_id} ring overlay")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output_dir / f"{image_id}_ring_overlay.png", dpi=170)
    plt.close(fig)


def save_stage4_group_diagnostics(
    geometry: str,
    magnetic_field_mT: float,
    matched_group_df: pd.DataFrame,
    aggregated_group_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if matched_group_df.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for image_id, sub in matched_group_df.groupby("image_id", sort=True):
        ax.scatter(
            sub["ring_order"],
            sub["radius_px"],
            s=28,
            alpha=0.85,
            label=f"{image_id}",
        )

    if not aggregated_group_df.empty:
        ax.errorbar(
            aggregated_group_df["ring_order"],
            aggregated_group_df["mean_radius_px"],
            yerr=aggregated_group_df["sem_radius_px"],
            fmt="k-o",
            lw=1.2,
            ms=4,
            capsize=3,
            label="mean +/- SEM",
        )

    ax.set_xlabel("ring_order")
    ax.set_ylabel("radius [px]")
    ax.set_title(f"{geometry} | {magnetic_field_mT:.3f} mT repeat consistency")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=7)
    fig.tight_layout()
    stem = f"{geometry}_B{magnetic_field_mT:.3f}".replace(".", "p")
    fig.savefig(output_dir / f"{stem}_repeat_consistency.png", dpi=170)
    plt.close(fig)


def _save_errorbar_field_plot(
    df: pd.DataFrame,
    y_col: str,
    yerr_col: str,
    title: str,
    ylabel: str,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for geometry, sub in df.groupby("geometry", sort=True):
        sub = sub.sort_values("magnetic_field_mT")
        ax.errorbar(
            sub["magnetic_field_mT"],
            sub[y_col],
            yerr=sub[yerr_col],
            fmt="o-",
            capsize=3,
            lw=1.2,
            ms=4,
            label=geometry,
        )
    ax.set_xlabel("magnetic field [mT]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_stage5_diagnostics(
    r2_df: pd.DataFrame,
    d_df: pd.DataFrame,
    delta_df: pd.DataFrame,
    ratio_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if not r2_df.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        for (geometry, field), sub in r2_df.groupby(["geometry", "magnetic_field_mT"], sort=True):
            sub = sub.sort_values("ring_order")
            ax.errorbar(
                sub["ring_order"],
                sub["r_squared_px2"],
                yerr=sub["sem_r_squared_px2"],
                fmt=".-",
                alpha=0.8,
                label=f"{geometry} B={field:.1f}",
            )
        ax.set_xlabel("ring_order")
        ax.set_ylabel("r^2 [px^2]")
        ax.set_title("r^2 by ring order and field")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=6)
        fig.tight_layout()
        fig.savefig(output_dir / "r_squared_summary.png", dpi=170)
        plt.close(fig)

    if not d_df.empty:
        d_field = (
            d_df.groupby(["geometry", "magnetic_field_mT"], as_index=False)
            .agg(D_px2=("D_px2", "mean"), sem_D_px2=("sem_D_px2", "mean"))
        )
        _save_errorbar_field_plot(
            d_field,
            y_col="D_px2",
            yerr_col="sem_D_px2",
            title="D vs magnetic field",
            ylabel="D [px^2]",
            path=output_dir / "D_vs_field.png",
        )

    if not delta_df.empty:
        delta_field = (
            delta_df.groupby(["geometry", "magnetic_field_mT"], as_index=False)
            .agg(delta_px2=("delta_px2", "mean"), sem_delta_px2=("sem_delta_px2", "mean"))
        )
        _save_errorbar_field_plot(
            delta_field,
            y_col="delta_px2",
            yerr_col="sem_delta_px2",
            title="delta vs magnetic field",
            ylabel="delta [px^2]",
            path=output_dir / "delta_vs_field.png",
        )

    if not ratio_df.empty:
        ratio_clean = ratio_df.dropna(subset=["delta_over_D", "sem_delta_over_D"]).copy()
        if not ratio_clean.empty:
            ratio_field = (
                ratio_clean.groupby(["geometry", "magnetic_field_mT"], as_index=False)
                .agg(
                    delta_over_D=("delta_over_D", "mean"),
                    sem_delta_over_D=("sem_delta_over_D", "mean"),
                )
            )
            _save_errorbar_field_plot(
                ratio_field,
                y_col="delta_over_D",
                yerr_col="sem_delta_over_D",
                title="delta/D vs magnetic field",
                ylabel="delta/D [a.u.]",
                path=output_dir / "delta_over_D_vs_field.png",
            )


def save_stage6_fit_diagnostics(
    fit_points_df: pd.DataFrame,
    fit_results_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if fit_points_df.empty or fit_results_df.empty:
        return

    for geometry, points in fit_points_df.groupby("geometry", sort=True):
        fr = fit_results_df[fit_results_df["geometry"] == geometry]
        if fr.empty:
            continue
        fit = fr.iloc[0]
        x = points["magnetic_field_mT"].to_numpy(dtype=float)
        y = points["y"].to_numpy(dtype=float)
        yerr = points["y_sem"].to_numpy(dtype=float)
        y_pred = points["y_pred"].to_numpy(dtype=float)
        resid = points["residual"].to_numpy(dtype=float)

        xs = np.linspace(float(np.min(x)), float(np.max(x)), 100)
        x_fit = xs / 1000.0 if str(fit["fit_x_unit"]) == "T" else xs
        y_fit_line = float(fit["slope"]) * x_fit + float(fit["intercept"])

        fig, axes = plt.subplots(2, 1, figsize=(6.8, 7.2), sharex=True)
        ax = axes[0]
        finite_err = np.isfinite(yerr) & (yerr > 0)
        if finite_err.any():
            ax.errorbar(
                x[finite_err],
                y[finite_err],
                yerr=yerr[finite_err],
                fmt="o",
                capsize=3,
                label="data +/- sem",
            )
        if (~finite_err).any():
            ax.scatter(x[~finite_err], y[~finite_err], marker="o", label="data (no sem)")
        ax.plot(xs, y_fit_line, "r-", lw=1.3, label="linear fit")
        ax.set_ylabel(str(fit["fit_quantity_column"]))
        ax.set_title(
            f"{geometry}: fit and residuals | mu_B={fit['mu_B_estimate_J_per_T']:.3e} +/- "
            f"{fit['mu_B_se_J_per_T']:.3e}"
        )
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)

        axr = axes[1]
        axr.axhline(0.0, color="k", lw=1.0)
        axr.scatter(x, resid, color="purple", s=28)
        axr.set_xlabel("magnetic field [mT]")
        axr.set_ylabel("residual")
        axr.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / f"{geometry}_fit_and_residuals.png", dpi=170)
        plt.close(fig)
