#!/usr/bin/env bash

# Process tracksets for every canonical trackset under data/in/tracks.
# Each trackset directory must use the naming scheme
# source-{source}_epoch-{epoch}_scenario-{scenario}_gcm-{gcm}. The script reads
# metadata from that directory name, then saves surface vector timesteps using
# the configured land cover, reduces them to footprints, creates maps, writes
# GeoTIFFs, generates track and accumulation plots and then pools all maps to
# determine mean and IQR values across provided tracksets at each location and
# return period.
#
# Set NAME and TRACK_ROOT to specify the region and input root.
# OUTPUT_DIR overrides the default output root, data/out.
# Set BBOX to four whitespace-separated coordinates: west south east north.
# LAND_COVER, ROUGHNESS_MAPPING, MAX_CPUS, and INTERP_DIST_FACTOR can also
# be overridden through environment variables.
# INPUT_WIND_LEVEL defaults to surface.
# SURF_TO_GRAD inherits Python's Vgradient / Vsurface default, 1 / 0.85.
# GRADIENT_HEIGHT_M inherits Python's shared gradient-reference height.

# Example usage:
# $ NAME=mur TRACK_ROOT=data/in/tracks/mur BBOX="56.79 -20.84 58.37 -19.59" ./scripts/run_all_tracksets.sh


set -euo pipefail

NAME="${NAME:-}"
if [[ -z "$NAME" || "$NAME" == . || "$NAME" == .. || "$NAME" == */* ]]; then
    echo "NAME must be a single directory name" >&2
    exit 2
fi
TRACK_ROOT="${TRACK_ROOT}"
BBOX_STRING="${BBOX}"
read -r -a BBOX <<< "$BBOX_STRING"
if [[ ${#BBOX[@]} -ne 4 ]]; then
    echo "BBOX must contain four whitespace-separated coordinates: west south east north" >&2
    exit 2
fi
MAX_CPUS="${MAX_CPUS:-1}"
RETURN_PERIODS=(5 10 20 50 100)
GRID_RESOLUTION=$(bc -l <<< "30 * 1 / (60 * 60)")  # 30 arc seconds
INTERP_DIST_FACTOR="${INTERP_DIST_FACTOR:-0.3}"
GWA4_DIR="data/in/land_cover/gwa4_esa_world_cover_2021_50m"
LAND_COVER="${LAND_COVER:-$GWA4_DIR/GWA4_ESA_WorldCover_2021_50m.tif}"
ROUGHNESS_MAPPING="${ROUGHNESS_MAPPING:-$GWA4_DIR/land_cover_to_surface_roughness.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-data/out}"
REGION_DIR="$OUTPUT_DIR/$NAME"
RP_DIR="$REGION_DIR/rp_maps/wind"
INPUT_WIND_LEVEL="${INPUT_WIND_LEVEL:-surface}"
SURF_TO_GRAD="${SURF_TO_GRAD:-}"
GRADIENT_HEIGHT_M="${GRADIENT_HEIGHT_M:-}"

SURF_TO_GRAD_ARGS=()
if [[ -n "$SURF_TO_GRAD" ]]; then
    SURF_TO_GRAD_ARGS=(--surf-to-grad "$SURF_TO_GRAD")
fi

GRADIENT_HEIGHT_ARGS=()
if [[ -n "$GRADIENT_HEIGHT_M" ]]; then
    GRADIENT_HEIGHT_ARGS=(--gradient-height-m "$GRADIENT_HEIGHT_M")
fi


while IFS= read -r -d '' tracks; do
    trackset_dir="$(dirname "$tracks")"
    metadata_dir="$trackset_dir"
    if [[ "$(basename "$metadata_dir")" == "0" ]]; then
        metadata_dir="$(dirname "$metadata_dir")"
    fi
    metadata_name="$(basename "$metadata_dir")"
    if [[ "$metadata_name" =~ ^source-([^_]+)_epoch-([0-9]+)_scenario-(.+)_gcm-(.+)$ ]]; then
        stem="${BASH_REMATCH[1]}_${BASH_REMATCH[3]}_${BASH_REMATCH[4]}_${BASH_REMATCH[2]}"
    else
        echo "Trackset folder is not canonical: $metadata_name" >&2
        exit 1
    fi
    wind_footprints="$REGION_DIR/wind_footprints/$stem.zarr"

    if [[ -e "$wind_footprints" ]] && pixi run python -c \
        'import sys; from malkus import WindFootprintSet; sys.exit(0 if WindFootprintSet.open(sys.argv[1]).complete else 1)' \
        "$wind_footprints"; then
        echo "Skipping $tracks: complete footprints already exist at $wind_footprints"
        continue
    fi

    scripts/run_trackset.sh \
        --name "$NAME" \
        --bbox "${BBOX[@]}" \
        --grid-resolution "$GRID_RESOLUTION" \
        --return-periods "$(IFS=,; echo "${RETURN_PERIODS[*]}")" \
        --max-cpus "$MAX_CPUS" \
        --interp-dist-factor "$INTERP_DIST_FACTOR" \
        --output-dir "$OUTPUT_DIR" \
        --tracks "$tracks" \
        --land-cover "$LAND_COVER" \
        --roughness-mapping "$ROUGHNESS_MAPPING" \
        --input-wind-level "$INPUT_WIND_LEVEL" \
        "${SURF_TO_GRAD_ARGS[@]}" \
        "${GRADIENT_HEIGHT_ARGS[@]}"
done < <(find "$TRACK_ROOT" -type f -path '*/tracks.geoparquet' -print0 | sort -z)

POOLED_RP_MAPS="$RP_DIR/pooled-contemporary.zarr"
POOLED_RP_PLOTS="$RP_DIR/pooled-contemporary-plots"
pixi run python scripts/pool_rp_maps.py \
    "$RP_DIR" \
    "$POOLED_RP_MAPS" \
    --epoch-before 2030 \
    --equal-source-weights
pixi run python scripts/plot_pooled_rp_maps.py \
    "$POOLED_RP_MAPS" \
    "$POOLED_RP_PLOTS"

POOLED_RP_MAPS="$RP_DIR/pooled-future.zarr"
POOLED_RP_PLOTS="$RP_DIR/pooled-future-plots"
pixi run python scripts/pool_rp_maps.py \
    "$RP_DIR" \
    "$POOLED_RP_MAPS" \
    --epoch-after 2030 \
    --equal-source-weights
pixi run python scripts/plot_pooled_rp_maps.py \
    "$POOLED_RP_MAPS" \
    "$POOLED_RP_PLOTS"
