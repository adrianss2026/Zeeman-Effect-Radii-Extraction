# Zeeman / Fabry-Perot Ring Radius Pipeline

This project extracts Fabry-Perot ring radii from Zeeman-effect images in a
modular and auditable way.

## Design principles

- Keep `transverse` and `longitudinal` as separate analysis groups.
- Treat pixel radii as geometry-specific unless calibration is added later.
- Use radial intensity profiles around a refined center as the primary method.
- Save diagnostics for every image so questionable fits are inspectable.
- Flag poor-quality images instead of returning silent failures.

## Planned staged implementation

1. Data model and metadata/image loading.
2. Preprocessing and center detection (with manual override).
3. Radial profile extraction and ring peak detection with subpixel refinement.
4. Repeat-group averaging by geometry + magnetic field.
5. Physics-ready transforms (r^2, D, delta, delta/D) and fit products.

## Quick start

1. Put images in `data/raw/`.
2. Fill `data/metadata/image_manifest.csv`.
3. Review and edit `configs/default.yaml`.
4. Run:

```bash
python "scripts/run_pipeline.py" --config "configs/default.yaml"
```

Current implementation includes Stage 1 through Stage 6.

## Manual center workflow

When automatic centering is unreliable, collect manual centers first:

```bash
python "scripts/pick_manual_centers.py" \
  --manifest "data/metadata/image_manifest.csv" \
  --raw-dir "data/raw" \
  --output-csv "outputs/manual_centers/manual_centers.csv"
```

Optional: write picks directly into the manifest:

```bash
python "scripts/pick_manual_centers.py" \
  --update-manifest
```

If `manual_center_x` and `manual_center_y` are present in the manifest,
Stage 2 uses them directly and skips automatic center optimization.
