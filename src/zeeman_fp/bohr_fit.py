from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .config import BohrFitConfig


@dataclass(frozen=True)
class BohrFitBundle:
    bohr_summary_df: pd.DataFrame
    per_geometry_fit_df: pd.DataFrame
    fit_points_df: pd.DataFrame
    qc_flags_df: pd.DataFrame


def _slope_to_muB_factor(config: BohrFitConfig) -> float:
    """
    Compute slope->mu_B conversion from the lab manual equations.

    DeltaE = h*c*Deltak, Deltak = (1/(2*mu*t))*(delta/D)
      - adjacent_sigma_pi: DeltaE = mu_B*B     -> factor = h*c/(2*mu*t)
      - outer_sigma_sigma: DeltaE = 2*mu_B*B   -> factor = h*c/(4*mu*t)
    """
    base = (
        config.planck_constant_J_s
        * config.speed_of_light_m_per_s
        / (2.0 * config.refractive_index_mu * config.etalon_thickness_m)
    )
    if config.splitting_interpretation == "adjacent_sigma_pi":
        return float(base)
    if config.splitting_interpretation == "outer_sigma_sigma":
        return float(base / 2.0)
    raise ValueError(
        "Unsupported splitting_interpretation: "
        f"{config.splitting_interpretation}"
    )


def _weighted_mean(y: np.ndarray, sigma: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(y) & np.isfinite(sigma) & (sigma > 0)
    if valid.sum() == 0:
        return float(np.nan), float(np.nan)
    yv = y[valid]
    sv = sigma[valid]
    w = 1.0 / (sv * sv)
    ybar = float(np.sum(w * yv) / np.sum(w))
    sy = float(np.sqrt(1.0 / np.sum(w)))
    return ybar, sy


def _aggregate_by_field(
    df: pd.DataFrame,
    y_col: str,
    sigma_col: str,
) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for field, sub in df.groupby("magnetic_field_mT", sort=True):
        y = sub[y_col].to_numpy(dtype=float)
        sy = sub[sigma_col].to_numpy(dtype=float) if sigma_col in sub.columns else np.full_like(y, np.nan)

        ybar_w, sy_w = _weighted_mean(y, sy)
        if np.isfinite(ybar_w) and np.isfinite(sy_w):
            ybar = ybar_w
            sybar = sy_w
            method = "weighted"
        else:
            y_valid = y[np.isfinite(y)]
            if y_valid.size == 0:
                continue
            ybar = float(np.mean(y_valid))
            sybar = float(np.std(y_valid, ddof=1) / np.sqrt(y_valid.size)) if y_valid.size > 1 else np.nan
            method = "unweighted"

        rows.append(
            {
                "magnetic_field_mT": float(field),
                "y_mean": ybar,
                "y_sem": sybar,
                "n_pairs": int(len(sub)),
                "aggregation_method": method,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("magnetic_field_mT").reset_index(drop=True)
    return out


def _fit_linear(
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray | None,
    use_weighted: bool,
    confidence_level: float,
) -> dict[str, float]:
    n = len(x)
    if n < 2:
        raise ValueError("Need at least 2 points for linear fit.")

    X = np.column_stack([x, np.ones_like(x)])
    if use_weighted and sigma is not None and np.all(np.isfinite(sigma)) and np.all(sigma > 0):
        w = 1.0 / (sigma * sigma)
        fit_mode = "weighted"
    else:
        w = np.ones_like(y)
        fit_mode = "unweighted"

    XtW = X.T * w
    XtWX = XtW @ X
    XtWy = XtW @ y
    cov_base = np.linalg.inv(XtWX)
    beta = cov_base @ XtWy
    slope = float(beta[0])
    intercept = float(beta[1])

    y_hat = X @ beta
    resid = y - y_hat
    dof = max(0, n - 2)
    cond_num = float(np.linalg.cond(XtWX))

    if fit_mode == "weighted" and sigma is not None:
        chi2 = float(np.sum((resid / sigma) ** 2))
        red_chi2 = float(chi2 / dof) if dof > 0 else np.nan
        cov = cov_base * (red_chi2 if np.isfinite(red_chi2) else 1.0)
    else:
        sse = float(np.sum(resid * resid))
        s2 = float(sse / dof) if dof > 0 else 0.0
        chi2 = np.nan
        red_chi2 = np.nan
        cov = cov_base * s2

    slope_se = float(np.sqrt(max(cov[0, 0], 0.0)))
    intercept_se = float(np.sqrt(max(cov[1, 1], 0.0)))
    cov01 = float(cov[0, 1])

    tcrit = float(student_t.ppf(0.5 + 0.5 * confidence_level, dof)) if dof > 0 else np.nan
    slope_ci_low = float(slope - tcrit * slope_se) if np.isfinite(tcrit) else np.nan
    slope_ci_high = float(slope + tcrit * slope_se) if np.isfinite(tcrit) else np.nan
    intercept_ci_low = float(intercept - tcrit * intercept_se) if np.isfinite(tcrit) else np.nan
    intercept_ci_high = float(intercept + tcrit * intercept_se) if np.isfinite(tcrit) else np.nan

    y_mean = float(np.mean(y))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    ss_res = float(np.sum(resid * resid))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan

    return {
        "fit_mode": fit_mode,
        "n_points": int(n),
        "dof": int(dof),
        "condition_number": cond_num,
        "slope": slope,
        "intercept": intercept,
        "slope_se": slope_se,
        "intercept_se": intercept_se,
        "cov_slope_intercept": cov01,
        "slope_ci_low": slope_ci_low,
        "slope_ci_high": slope_ci_high,
        "intercept_ci_low": intercept_ci_low,
        "intercept_ci_high": intercept_ci_high,
        "r_squared": r2,
        "chi2": chi2,
        "reduced_chi2": red_chi2,
    }


def fit_bohr_magneton_from_stage5(
    stage5_ratio_df: pd.DataFrame,
    config: BohrFitConfig,
) -> BohrFitBundle:
    """
    Fit Zeeman quantity vs magnetic field and convert slope to mu_B.

    IMPORTANT: this fit assumes Stage 5 delta pairing corresponds to the intended
    physical split components. If ring/component assignment is wrong, mu_B is biased.
    The slope->mu_B conversion factor is computed from h, c, mu, t, and
    splitting_interpretation in config.
    """
    y_col = config.fit_quantity_column
    sy_col = config.fit_uncertainty_column

    needed = {"geometry", "magnetic_field_mT", y_col}
    missing = needed - set(stage5_ratio_df.columns)
    if missing:
        raise ValueError(f"Stage 5 ratio table missing columns: {sorted(missing)}")

    fit_rows: list[dict[str, float | str]] = []
    qc_rows: list[dict[str, str | float]] = []
    points_rows: list[dict[str, float | str]] = []
    slope_to_muB_factor = _slope_to_muB_factor(config)

    def add_qc(geometry: str, quality_flag: str, severity: str) -> None:
        qc_rows.append(
            {
                "geometry": geometry,
                "quality_flag": quality_flag,
                "severity": severity,
            }
        )

    for geometry, sub in stage5_ratio_df.groupby("geometry", sort=True):
        sub_valid = sub.copy()
        sub_valid = sub_valid[np.isfinite(sub_valid[y_col].astype(float))]
        if sy_col in sub_valid.columns:
            sub_valid = sub_valid[np.isfinite(sub_valid[sy_col].astype(float))]

        field_points = _aggregate_by_field(sub_valid, y_col=y_col, sigma_col=sy_col)
        if field_points.empty:
            add_qc(geometry=geometry, quality_flag="no_valid_fit_points", severity="error")
            continue

        x_mT = field_points["magnetic_field_mT"].to_numpy(dtype=float)
        x_fit = x_mT / 1000.0 if config.convert_field_mT_to_T else x_mT
        y_fit = field_points["y_mean"].to_numpy(dtype=float)
        sy_fit = field_points["y_sem"].to_numpy(dtype=float)
        if not np.all(np.isfinite(sy_fit)) or np.any(sy_fit <= 0):
            sy_for_fit: np.ndarray | None = None
        else:
            sy_for_fit = sy_fit

        if len(x_fit) < config.min_field_points:
            add_qc(geometry=geometry, quality_flag="too_few_field_points", severity="warning")

        fit = _fit_linear(
            x=x_fit,
            y=y_fit,
            sigma=sy_for_fit,
            use_weighted=config.use_weighted_fit,
            confidence_level=config.confidence_level,
        )

        slope = float(fit["slope"])
        slope_se = float(fit["slope_se"])
        intercept = float(fit["intercept"])
        intercept_se = float(fit["intercept_se"])

        mu_b = slope * slope_to_muB_factor
        mu_b_se = abs(slope_to_muB_factor) * slope_se
        accepted = config.accepted_muB_J_per_T
        pct_error = float(100.0 * (mu_b - accepted) / accepted) if accepted != 0 else np.nan

        fit_row = {
            "geometry": geometry,
            "fit_quantity_column": y_col,
            "fit_uncertainty_column": sy_col,
            "fit_x_unit": "T" if config.convert_field_mT_to_T else "mT",
            "n_field_points": int(fit["n_points"]),
            "fit_mode": fit["fit_mode"],
            "splitting_interpretation": config.splitting_interpretation,
            "refractive_index_mu": float(config.refractive_index_mu),
            "etalon_thickness_m": float(config.etalon_thickness_m),
            "planck_constant_J_s": float(config.planck_constant_J_s),
            "speed_of_light_m_per_s": float(config.speed_of_light_m_per_s),
            "slope_to_muB_factor_J": float(slope_to_muB_factor),
            "slope": slope,
            "slope_se": slope_se,
            "slope_ci_low": float(fit["slope_ci_low"]),
            "slope_ci_high": float(fit["slope_ci_high"]),
            "intercept": intercept,
            "intercept_se": intercept_se,
            "intercept_ci_low": float(fit["intercept_ci_low"]),
            "intercept_ci_high": float(fit["intercept_ci_high"]),
            "cov_slope_intercept": float(fit["cov_slope_intercept"]),
            "condition_number": float(fit["condition_number"]),
            "r_squared": float(fit["r_squared"]),
            "chi2": float(fit["chi2"]),
            "reduced_chi2": float(fit["reduced_chi2"]),
            "mu_B_estimate_J_per_T": float(mu_b),
            "mu_B_se_J_per_T": float(mu_b_se),
            "accepted_mu_B_J_per_T": float(accepted),
            "percent_error_mu_B": pct_error,
            "delta_pairing_assumption": (
                "Stage5 delta definition and chosen splitting_interpretation "
                "must match the physical component pairing; manual validation required."
            ),
        }
        fit_rows.append(fit_row)

        for _, p in field_points.iterrows():
            y_pred = slope * (float(p["magnetic_field_mT"]) / 1000.0 if config.convert_field_mT_to_T else float(p["magnetic_field_mT"])) + intercept
            points_rows.append(
                {
                    "geometry": geometry,
                    "magnetic_field_mT": float(p["magnetic_field_mT"]),
                    "x_fit": float((float(p["magnetic_field_mT"]) / 1000.0) if config.convert_field_mT_to_T else float(p["magnetic_field_mT"])),
                    "y": float(p["y_mean"]),
                    "y_sem": float(p["y_sem"]) if np.isfinite(p["y_sem"]) else np.nan,
                    "n_pairs": int(p["n_pairs"]),
                    "y_pred": float(y_pred),
                    "residual": float(p["y_mean"] - y_pred),
                }
            )

        # QC checks
        if float(fit["condition_number"]) > config.max_condition_number:
            add_qc(
                geometry=geometry,
                quality_flag="unstable_fit_covariance",
                severity="error",
            )
        if abs(slope) > 0 and (slope_se / abs(slope)) > config.max_relative_slope_uncertainty:
            add_qc(
                geometry=geometry,
                quality_flag="large_slope_uncertainty",
                severity="warning",
            )
        if abs(mu_b) > 0 and (mu_b_se / abs(mu_b)) > config.max_relative_muB_uncertainty:
            add_qc(
                geometry=geometry,
                quality_flag="large_muB_uncertainty",
                severity="warning",
            )
        if intercept_se > 0 and abs(intercept) > config.intercept_sigma_limit * intercept_se:
            add_qc(
                geometry=geometry,
                quality_flag="suspicious_intercept",
                severity="warning",
            )
        red_chi2 = float(fit["reduced_chi2"])
        if np.isfinite(red_chi2) and red_chi2 > config.max_reduced_chi2:
            add_qc(geometry=geometry, quality_flag="poor_weighted_fit", severity="error")

    fit_df = pd.DataFrame(fit_rows)
    points_df = pd.DataFrame(points_rows)
    qc_df = pd.DataFrame(qc_rows).drop_duplicates()

    if not fit_df.empty:
        fit_df = fit_df.sort_values("geometry").reset_index(drop=True)
    if not points_df.empty:
        points_df = points_df.sort_values(["geometry", "magnetic_field_mT"]).reset_index(drop=True)
    if not qc_df.empty:
        qc_df = qc_df.sort_values(["geometry", "quality_flag"]).reset_index(drop=True)

    # bohr_summary is intentionally concise for reporting.
    bohr_summary = fit_df[
        [
            "geometry",
            "n_field_points",
            "fit_mode",
            "splitting_interpretation",
            "slope_to_muB_factor_J",
            "slope",
            "slope_se",
            "intercept",
            "intercept_se",
            "mu_B_estimate_J_per_T",
            "mu_B_se_J_per_T",
            "accepted_mu_B_J_per_T",
            "percent_error_mu_B",
            "r_squared",
            "reduced_chi2",
        ]
    ].copy() if not fit_df.empty else pd.DataFrame()

    return BohrFitBundle(
        bohr_summary_df=bohr_summary,
        per_geometry_fit_df=fit_df,
        fit_points_df=points_df,
        qc_flags_df=qc_df,
    )
