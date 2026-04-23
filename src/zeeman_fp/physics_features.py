from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import PhysicsFeaturesConfig
from .uncertainty import sigma_difference, sigma_r_squared, sigma_ratio


@dataclass(frozen=True)
class PhysicsFeaturesBundle:
    r2_df: pd.DataFrame
    d_df: pd.DataFrame
    delta_df: pd.DataFrame
    ratio_df: pd.DataFrame
    qc_flags_df: pd.DataFrame


def compute_physics_features(
    aggregated_df: pd.DataFrame,
    config: PhysicsFeaturesConfig,
) -> PhysicsFeaturesBundle:
    """
    Build fit-ready Zeeman/Fabry-Perot derived quantities from aggregated radii.

    Fabry-Perot analysis is naturally expressed in r^2 because interference
    conditions become approximately linear in squared-radius coordinates.

    Stage-5 physics model used here:
    - Ring sequence is assumed to repeat by multiplet blocks (default triplets):
      [sigma_minus, pi, sigma_plus].
    - D is computed from SAME component in adjacent order blocks.
    - delta is computed from split-component distances within the SAME block.
    This avoids the previous algebraic identity that forced delta/D to 2.
    """
    req = {
        "geometry",
        "magnetic_field_mT",
        "ring_order",
        "mean_radius_px",
        "sem_radius_px",
        "repeat_count_used",
    }
    missing = req - set(aggregated_df.columns)
    if missing:
        raise ValueError(f"Aggregated radii missing columns: {sorted(missing)}")

    if config.multiplet_size < 2:
        raise ValueError("physics_features.multiplet_size must be >= 2")

    rows_r2: list[dict[str, object]] = []
    rows_d: list[dict[str, object]] = []
    rows_delta: list[dict[str, object]] = []
    rows_ratio: list[dict[str, object]] = []
    qc_rows: list[dict[str, object]] = []

    def add_qc(
        geometry: str,
        field: float,
        ring_order: int,
        quality_flag: str,
        severity: str,
    ) -> None:
        qc_rows.append(
            {
                "geometry": geometry,
                "magnetic_field_mT": float(field),
                "ring_order": int(ring_order),
                "quality_flag": quality_flag,
                "severity": severity,
            }
        )

    for (geometry, field), g in aggregated_df.groupby(
        ["geometry", "magnetic_field_mT"], sort=True
    ):
        g = g.sort_values("ring_order").reset_index(drop=True)
        by_order = {int(r["ring_order"]): r for _, r in g.iterrows()}
        orders = sorted(by_order.keys())

        # Attach assumed block/component labels from rank order.
        block_by_order: dict[int, int] = {}
        comp_idx_by_order: dict[int, int] = {}
        comp_name_by_order: dict[int, str] = {}
        for order in orders:
            comp_idx = int(order % config.multiplet_size)
            block = int(order // config.multiplet_size)
            block_by_order[order] = block
            comp_idx_by_order[order] = comp_idx
            comp_name_by_order[order] = config.component_order[comp_idx]

        # Per-ring r^2 and propagated uncertainty.
        for order in orders:
            row = by_order[order]
            r = float(row["mean_radius_px"])
            sr = float(row["sem_radius_px"])
            r2 = r * r
            sr2 = sigma_r_squared(r, sr)
            rows_r2.append(
                {
                    "geometry": geometry,
                    "magnetic_field_mT": float(field),
                    "ring_order": order,
                    "order_block": block_by_order[order],
                    "component_index": comp_idx_by_order[order],
                    "component_label": comp_name_by_order[order],
                    "mean_radius_px": r,
                    "sem_radius_px": sr,
                    "r_squared_px2": r2,
                    "sem_r_squared_px2": sr2,
                    "repeat_count_used": int(row["repeat_count_used"]),
                }
            )

        # D from same-component adjacent block differences.
        # Example (triplet model): D_sigma- uses (block n+1 sigma-) - (block n sigma-).
        d_by_block_component: dict[tuple[int, int], tuple[float, float]] = {}
        for order in orders:
            o2 = order + config.multiplet_size
            if o2 not in by_order:
                add_qc(
                    geometry=geometry,
                    field=float(field),
                    ring_order=order,
                    quality_flag="D_missing_same_component_next_block",
                    severity="warning",
                )
                continue

            r1 = float(by_order[order]["mean_radius_px"])
            sr1 = float(by_order[order]["sem_radius_px"])
            r2 = float(by_order[o2]["mean_radius_px"])
            sr2 = float(by_order[o2]["sem_radius_px"])
            y1 = r1 * r1
            y2 = r2 * r2
            sy1 = sigma_r_squared(r1, sr1)
            sy2 = sigma_r_squared(r2, sr2)
            D = y2 - y1
            sD = sigma_difference(sy1, sy2)

            rows_d.append(
                {
                    "geometry": geometry,
                    "magnetic_field_mT": float(field),
                    "ring_order_low": order,
                    "ring_order_high": o2,
                    "order_block_low": block_by_order[order],
                    "order_block_high": block_by_order[o2],
                    "component_index": comp_idx_by_order[order],
                    "component_label": comp_name_by_order[order],
                    "D_px2": D,
                    "sem_D_px2": sD,
                }
            )
            d_by_block_component[(block_by_order[order], comp_idx_by_order[order])] = (D, sD)

            if abs(D) < config.min_abs_D_px2:
                add_qc(
                    geometry=geometry,
                    field=float(field),
                    ring_order=order,
                    quality_flag="D_near_zero",
                    severity="warning",
                )
            if abs(D) > 0 and (sD / abs(D)) > config.uncertainty_blowup_ratio:
                add_qc(
                    geometry=geometry,
                    field=float(field),
                    ring_order=order,
                    quality_flag="D_uncertainty_blowup",
                    severity="error",
                )

        # delta from split-component spacing WITHIN same block.
        # adjacent_sigma_pi: pairs (sigma-,pi) and (pi,sigma+)
        # outer_sigma_sigma: pair (sigma-,sigma+)
        if config.delta_pair_mode == "adjacent_sigma_pi":
            component_pairs = [(0, 1), (1, 2)]
        else:
            component_pairs = [(0, 2)]

        blocks = sorted(set(block_by_order.values()))
        for block in blocks:
            for c_low, c_high in component_pairs:
                o_low = block * config.multiplet_size + c_low
                o_high = block * config.multiplet_size + c_high
                if o_low not in by_order or o_high not in by_order:
                    add_qc(
                        geometry=geometry,
                        field=float(field),
                        ring_order=o_low,
                        quality_flag="delta_missing_component_pair",
                        severity="warning",
                    )
                    continue

                r1 = float(by_order[o_low]["mean_radius_px"])
                sr1 = float(by_order[o_low]["sem_radius_px"])
                r2 = float(by_order[o_high]["mean_radius_px"])
                sr2 = float(by_order[o_high]["sem_radius_px"])
                y1 = r1 * r1
                y2 = r2 * r2
                sy1 = sigma_r_squared(r1, sr1)
                sy2 = sigma_r_squared(r2, sr2)
                delta = y2 - y1
                sdelta = sigma_difference(sy1, sy2)

                rows_delta.append(
                    {
                        "geometry": geometry,
                        "magnetic_field_mT": float(field),
                        "order_block": block,
                        "ring_order_low": o_low,
                        "ring_order_high": o_high,
                        "component_index_low": c_low,
                        "component_index_high": c_high,
                        "component_label_low": config.component_order[c_low],
                        "component_label_high": config.component_order[c_high],
                        "delta_pair_mode": config.delta_pair_mode,
                        "delta_px2": delta,
                        "sem_delta_px2": sdelta,
                    }
                )

                if abs(delta) > 0 and (sdelta / abs(delta)) > config.uncertainty_blowup_ratio:
                    add_qc(
                        geometry=geometry,
                        field=float(field),
                        ring_order=o_low,
                        quality_flag="delta_uncertainty_blowup",
                        severity="error",
                    )

                # D reference: average same-component D for involved components, same block.
                d_terms = []
                for comp_idx in sorted(set([c_low, c_high])):
                    key = (block, comp_idx)
                    if key in d_by_block_component:
                        d_terms.append(d_by_block_component[key])
                if not d_terms:
                    add_qc(
                        geometry=geometry,
                        field=float(field),
                        ring_order=o_low,
                        quality_flag="ratio_missing_D_reference",
                        severity="warning",
                    )
                    continue

                d_vals = [x[0] for x in d_terms]
                sd_vals = [x[1] for x in d_terms]
                D_ref = float(sum(d_vals) / len(d_vals))
                sD_ref = float(sum(sd_vals) / len(sd_vals))

                ratio = None
                sratio = None
                if abs(D_ref) >= config.min_abs_D_px2:
                    ratio = float(delta / D_ref)
                    sratio = sigma_ratio(delta, sdelta, D_ref, sD_ref)
                else:
                    add_qc(
                        geometry=geometry,
                        field=float(field),
                        ring_order=o_low,
                        quality_flag="ratio_D_reference_near_zero",
                        severity="warning",
                    )

                rows_ratio.append(
                    {
                        "geometry": geometry,
                        "magnetic_field_mT": float(field),
                        "order_block": block,
                        "ring_order_low": o_low,
                        "ring_order_high": o_high,
                        "component_index_low": c_low,
                        "component_index_high": c_high,
                        "component_label_low": config.component_order[c_low],
                        "component_label_high": config.component_order[c_high],
                        "delta_pair_mode": config.delta_pair_mode,
                        "delta_px2": delta,
                        "sem_delta_px2": sdelta,
                        "D_reference_px2": D_ref,
                        "sem_D_reference_px2": sD_ref,
                        "delta_over_D": ratio,
                        "sem_delta_over_D": sratio,
                    }
                )

                if ratio is not None and sratio is not None and abs(ratio) > 0:
                    if (sratio / abs(ratio)) > config.uncertainty_blowup_ratio:
                        add_qc(
                            geometry=geometry,
                            field=float(field),
                            ring_order=o_low,
                            quality_flag="ratio_uncertainty_blowup",
                            severity="error",
                        )

    r2_df = pd.DataFrame(rows_r2)
    d_df = pd.DataFrame(rows_d)
    delta_df = pd.DataFrame(rows_delta)
    ratio_df = pd.DataFrame(rows_ratio)
    qc_df = pd.DataFrame(qc_rows).drop_duplicates()

    for df, cols in [
        (r2_df, ["geometry", "magnetic_field_mT", "ring_order"]),
        (d_df, ["geometry", "magnetic_field_mT", "ring_order_low"]),
        (delta_df, ["geometry", "magnetic_field_mT", "ring_order_low"]),
        (ratio_df, ["geometry", "magnetic_field_mT", "ring_order_low"]),
        (qc_df, ["geometry", "magnetic_field_mT", "ring_order"]),
    ]:
        if not df.empty:
            df.sort_values(cols, inplace=True)
            df.reset_index(drop=True, inplace=True)

    return PhysicsFeaturesBundle(
        r2_df=r2_df,
        d_df=d_df,
        delta_df=delta_df,
        ratio_df=ratio_df,
        qc_flags_df=qc_df,
    )
