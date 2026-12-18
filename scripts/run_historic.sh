#!/usr/bin/env bash

# Compute IBTrACS surface winds, footprints, hazard maps and plots using
# fixed temporal interpolation. Run from the repository root.

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: run_historic.sh --name NAME --bbox WEST SOUTH EAST NORTH [OPTIONS]

Example:
  scripts/run_historic.sh --name lesser-antilles --bbox -65 10 -58 20 --max-cpus 4

Options:
  --tracks PATH              IBTrACS Parquet/GeoParquet file (default: global epoch-2020 catalogue)
  --interp-temp-freq FREQ     Fixed interpolation frequency (default: 1h)
  --grid-resolution DEGREES   Wind-grid resolution (default: 0.05)
  --return-periods PERIODS    Comma-separated return periods (default: 5,10,20)
  --max-cpus N               Maximum worker processes (default: 1)
  --output-dir DIR           Output root (default: data/out). Products go under DIR/NAME.
  --station-observations DIR Save only winds at cells with Weather Underground reports under DIR
  --land-cover PATH          Land-cover raster (default: GWA4 ESA WorldCover 2021, 50 m)
  --roughness-mapping PATH   Roughness CSV (default: GWA4 mapping beside the raster)
  --input-wind-level LEVEL   surface or gradient (default: surface)
  --surf-to-grad FACTOR      Vgradient / Vsurface (default: 1/0.85, approximately 1.17647)
  --gradient-height-m HEIGHT Gradient-reference height in metres (default: shared Python setting)
  -h, --help                 Show this help

Output filenames include the interpolation frequency, e.g. ibtracs_none_none_2020_1h.
EOF
}

NAME=""
BBOX=()
TRACKS="data/in/tracks/global/source-ibtracs_epoch-2020_scenario-none_gcm-none/tracks.geoparquet"
INTERP_TEMP_FREQ="1h"
GRID_RESOLUTION="0.05"
RETURN_PERIODS_CSV="5,10,20"
MAX_CPUS="1"
OUTPUT_DIR="data/out"
GWA4_DIR="data/in/land_cover/gwa4_esa_world_cover_2021_50m"
LAND_COVER="$GWA4_DIR/GWA4_ESA_WorldCover_2021_50m.tif"
ROUGHNESS_MAPPING="$GWA4_DIR/land_cover_to_surface_roughness.csv"
INPUT_WIND_LEVEL="surface"
SURF_TO_GRAD=""  # Omit the option to inherit Python's DEFAULT_SURF_TO_GRAD = 1 / 0.85.
GRADIENT_HEIGHT_M=""  # Inherit DEFAULT_GRADIENT_HEIGHT_M unless overridden.
STATION_OBSERVATIONS=""

while (($#)); do
    case "$1" in
        --name) NAME="$2"; shift 2 ;;
        --bbox) BBOX=("$2" "$3" "$4" "$5"); shift 5 ;;
        --tracks) TRACKS="$2"; shift 2 ;;
        --interp-temp-freq) INTERP_TEMP_FREQ="$2"; shift 2 ;;
        --grid-resolution) GRID_RESOLUTION="$2"; shift 2 ;;
        --return-periods) RETURN_PERIODS_CSV="$2"; shift 2 ;;
        --max-cpus) MAX_CPUS="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --land-cover) LAND_COVER="$2"; shift 2 ;;
        --roughness-mapping) ROUGHNESS_MAPPING="$2"; shift 2 ;;
        --input-wind-level) INPUT_WIND_LEVEL="$2"; shift 2 ;;
        --surf-to-grad) SURF_TO_GRAD="$2"; shift 2 ;;
        --gradient-height-m) GRADIENT_HEIGHT_M="$2"; shift 2 ;;
        --station-observations) STATION_OBSERVATIONS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

SURF_TO_GRAD_ARGS=()
if [[ -n "$SURF_TO_GRAD" ]]; then
    SURF_TO_GRAD_ARGS=(--surf-to-grad "$SURF_TO_GRAD")
fi

GRADIENT_HEIGHT_ARGS=()
if [[ -n "$GRADIENT_HEIGHT_M" ]]; then
    GRADIENT_HEIGHT_ARGS=(--gradient-height-m "$GRADIENT_HEIGHT_M")
fi

if [[ -z "$NAME" || ${#BBOX[@]} -ne 4 ]]; then
    echo "--name and --bbox WEST SOUTH EAST NORTH are required" >&2
    usage >&2
    exit 2
fi
if [[ "$NAME" == . || "$NAME" == .. || "$NAME" == */* ]]; then
    echo "--name must be a single directory name" >&2
    exit 2
fi
if [[ -z "$OUTPUT_DIR" ]]; then
    echo "--output-dir must be nonempty" >&2
    usage >&2
    exit 2
fi

IFS=',' read -r -a RETURN_PERIODS <<< "$RETURN_PERIODS_CSV"
TRACKSET_DIR="$(dirname "$TRACKS")"
if [[ "$(basename "$TRACKSET_DIR")" == "0" ]]; then
    TRACKSET_DIR="$(dirname "$TRACKSET_DIR")"
fi
TRACKSET_NAME="$(basename "$TRACKSET_DIR")"
if [[ "$TRACKSET_NAME" =~ ^source-ibtracs_epoch-([0-9]+)_scenario-(.+)_gcm-(.+)$ ]]; then
    EPOCH="${BASH_REMATCH[1]}"
    SCENARIO="${BASH_REMATCH[2]}"
    GCM="${BASH_REMATCH[3]}"
else
    echo "TRACKS must point to a canonical IBTrACS trackset: $TRACKS" >&2
    exit 1
fi

# Include the temporal frequency so different interpolation runs have separate stores.
STEM="ibtracs_${SCENARIO}_${GCM}_${EPOCH}_${INTERP_TEMP_FREQ}"
REGION_DIR="$OUTPUT_DIR/$NAME"

if [[ -n "$STATION_OBSERVATIONS" ]]; then
    exec pixi run python scripts/trackset_to_station_winds.py \
        "$TRACKS" \
        --station-observations "$STATION_OBSERVATIONS" \
        --output "$REGION_DIR/wind_timeseries/${STEM}_stations.zarr" \
        --land-cover "$LAND_COVER" \
        --roughness-mapping "$ROUGHNESS_MAPPING" \
        --bbox "${BBOX[@]}" \
        --grid-resolution-deg "$GRID_RESOLUTION" \
        --scenario "$SCENARIO" \
        --gcm "$GCM" \
        --epoch "$EPOCH" \
        --input-wind-level "$INPUT_WIND_LEVEL" \
        "${SURF_TO_GRAD_ARGS[@]}" \
        "${GRADIENT_HEIGHT_ARGS[@]}" \
        --interp-temp-freq "$INTERP_TEMP_FREQ" \
        --max-cpus "$MAX_CPUS"
fi

WIND_FOOTPRINTS="$REGION_DIR/wind_footprints/$STEM.zarr"
TRACK_PLOTS="$REGION_DIR/wind_footprints/${STEM}_track-plots"
RP_DIR="$REGION_DIR/rp_maps/wind/historic"

pixi run python scripts/trackset_to_rp_maps.py \
    "$TRACKS" \
    --land-cover "$LAND_COVER" \
    --roughness-mapping "$ROUGHNESS_MAPPING" \
    --bbox "${BBOX[@]}" \
    --grid-resolution-deg "$GRID_RESOLUTION" \
    --return-periods "${RETURN_PERIODS[@]}" \
    --source ibtracs \
    --scenario "$SCENARIO" \
    --gcm "$GCM" \
    --epoch "$EPOCH" \
    --wind-fields "$WIND_FOOTPRINTS" \
    --wind-timesteps "$REGION_DIR/wind_timeseries/$STEM.zarr" \
    --input-wind-level "$INPUT_WIND_LEVEL" \
    "${SURF_TO_GRAD_ARGS[@]}" \
    "${GRADIENT_HEIGHT_ARGS[@]}" \
    --rp-maps "$RP_DIR/$STEM.zarr" \
    --rp-geotiffs "$RP_DIR/$STEM" \
    --interp-temp-freq "$INTERP_TEMP_FREQ" \
    --max-cpus "$MAX_CPUS"

pixi run python scripts/plot_track_footprints.py \
    "$TRACKS" \
    "$WIND_FOOTPRINTS" \
    "$TRACK_PLOTS" \
    --most-intense \
    --max-tracks 100 \
    --max-cpus "$MAX_CPUS"

pixi run python scripts/plot_rp_map_accumulation.py \
    "$WIND_FOOTPRINTS" \
    "$RP_DIR/$STEM.gif" \
    --return-periods "${RETURN_PERIODS[@]}" \
    --max-cpus "$MAX_CPUS"
