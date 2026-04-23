from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manually click Fabry-Perot centers and save coordinates."
    )
    parser.add_argument(
        "--manifest",
        default="data/metadata/image_manifest.csv",
        help="Path to image manifest CSV.",
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Directory containing raw image files.",
    )
    parser.add_argument(
        "--output-csv",
        default="outputs/manual_centers/manual_centers.csv",
        help="Where to save clicked center coordinates.",
    )
    parser.add_argument(
        "--geometry",
        choices=["transverse", "longitudinal"],
        default=None,
        help="Optional geometry filter.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-pick centers even if already in output CSV.",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Write clicked centers directly into manifest columns.",
    )
    return parser.parse_args()


def _load_image_rgb(path: Path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _pick_one_center(image_rgb, title: str) -> tuple[float, float] | None:
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image_rgb)
    ax.set_title(title + "\nClick center once, then close window. Close without click to skip.")
    ax.set_axis_off()
    pts = plt.ginput(1, timeout=-1, show_clicks=True)
    plt.close(fig)
    if not pts:
        return None
    x, y = pts[0]
    return (float(x), float(y))


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    raw_dir = Path(args.raw_dir).resolve()
    output_csv = Path(args.output_csv).resolve()

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw image directory not found: {raw_dir}")

    df = pd.read_csv(manifest_path)
    if args.geometry is not None:
        df = df[df["geometry"].astype(str).str.lower() == args.geometry].copy()
    df = df.sort_values(["geometry", "magnetic_field_mT", "trial_index"]).reset_index(drop=True)

    existing = pd.DataFrame(columns=["image_id", "manual_center_x", "manual_center_y"])
    if output_csv.exists():
        existing = pd.read_csv(output_csv)
        for col in ["image_id", "manual_center_x", "manual_center_y"]:
            if col not in existing.columns:
                raise ValueError(f"Existing output CSV missing column: {col}")
        existing = existing[["image_id", "manual_center_x", "manual_center_y"]]

    picked_by_id = {
        str(r["image_id"]): (float(r["manual_center_x"]), float(r["manual_center_y"]))
        for _, r in existing.iterrows()
        if pd.notna(r["manual_center_x"]) and pd.notna(r["manual_center_y"])
    }
    new_rows: list[dict[str, object]] = []

    total = len(df)
    for idx, row in df.iterrows():
        image_id = str(row["image_id"])
        file_name = str(row["file_name"])
        image_path = raw_dir / file_name
        if not image_path.exists():
            print(f"[{idx+1}/{total}] {image_id}: missing image file, skipping ({image_path})")
            continue

        if (not args.overwrite) and image_id in picked_by_id:
            x_old, y_old = picked_by_id[image_id]
            new_rows.append(
                {
                    "image_id": image_id,
                    "manual_center_x": x_old,
                    "manual_center_y": y_old,
                }
            )
            print(f"[{idx+1}/{total}] {image_id}: keeping existing pick ({x_old:.2f}, {y_old:.2f})")
            continue

        image_rgb = _load_image_rgb(image_path)
        title = (
            f"{image_id} | {row['geometry']} | B={row['magnetic_field_mT']} mT | "
            f"trial={row['trial_index']}"
        )
        center = _pick_one_center(image_rgb, title)
        if center is None:
            print(f"[{idx+1}/{total}] {image_id}: skipped (no click)")
            continue

        cx, cy = center
        new_rows.append(
            {
                "image_id": image_id,
                "manual_center_x": cx,
                "manual_center_y": cy,
            }
        )
        print(f"[{idx+1}/{total}] {image_id}: saved ({cx:.2f}, {cy:.2f})")

    out_df = pd.DataFrame(new_rows).drop_duplicates(subset=["image_id"], keep="last")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)
    print(f"Wrote manual centers: {output_csv}")

    if args.update_manifest:
        merged = pd.read_csv(manifest_path)
        merged = merged.merge(out_df, on="image_id", how="left", suffixes=("", "_picked"))
        has_x = merged["manual_center_x_picked"].notna()
        has_y = merged["manual_center_y_picked"].notna()
        merged.loc[has_x, "manual_center_x"] = merged.loc[has_x, "manual_center_x_picked"]
        merged.loc[has_y, "manual_center_y"] = merged.loc[has_y, "manual_center_y_picked"]
        merged = merged.drop(columns=["manual_center_x_picked", "manual_center_y_picked"])
        merged.to_csv(manifest_path, index=False)
        print(f"Updated manifest manual centers: {manifest_path}")


if __name__ == "__main__":
    main()
