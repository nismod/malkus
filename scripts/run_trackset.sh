#!/usr/bin/env bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: run_trackset.sh \
  --name NAME --bbox WEST SOUTH EAST NORTH \
  --grid-resolution RESOLUTION --return-periods PERIODS \
  --max-cpus N --interp-dist-factor FACTOR [--output-dir DIR] \
  --tracks PATH --land-cover PATH --roughness-mapping PATH

--return-periods accepts a comma-separated list, for example: 5,10,20,50,100.
--output-dir sets the output root (default: data/out). Products go under DIR/NAME.
Optional: --input-wind-level surface|gradient --surf-to-grad FACTOR --gradient-height-m HEIGHT
--surf-to-grad is Vgradient / Vsurface; default: 1/0.85 (approximately 1.17647).
--gradient-height-m overrides the shared Python gradient-reference height, in metres.
EOF
}

NAME=""
BBOX=()
GRID_RESOLUTION=""
RETURN_PERIODS_CSV=""
MAX_CPUS=""
INTERP_DIST_FACTOR=""
OUTPUT_DIR="data/out"
TRACKS=""
LAND_COVER=""
ROUGHNESS_MAPPING=""
INPUT_WIND_LEVEL="surface"
SURF_TO_GRAD=""  # Omit the option to inherit Python's DEFAULT_SURF_TO_GRAD = 1 / 0.85.
GRADIENT_HEIGHT_M=""  # Inherit DEFAULT_GRADIENT_HEIGHT_M unless overridden.

while (($#)); do
    case "$1" in
        --name) NAME="$2"; shift 2 ;;
        --bbox) BBOX=("$2" "$3" "$4" "$5"); shift 5 ;;
        --grid-resolution) GRID_RESOLUTION="$2"; shift 2 ;;
        --return-periods) RETURN_PERIODS_CSV="$2"; shift 2 ;;
        --max-cpus) MAX_CPUS="$2"; shift 2 ;;
        --interp-dist-factor) INTERP_DIST_FACTOR="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --tracks) TRACKS="$2"; shift 2 ;;
        --land-cover) LAND_COVER="$2"; shift 2 ;;
        --roughness-mapping) ROUGHNESS_MAPPING="$2"; shift 2 ;;
        --input-wind-level) INPUT_WIND_LEVEL="$2"; shift 2 ;;
        --surf-to-grad) SURF_TO_GRAD="$2"; shift 2 ;;
        --gradient-height-m) GRADIENT_HEIGHT_M="$2"; shift 2 ;;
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

if [[ -z "$OUTPUT_DIR" ]]; then
    echo "--output-dir must be nonempty" >&2
    usage >&2
    exit 2
fi
if [[ -z "$NAME" || ${#BBOX[@]} -ne 4 || -z "$GRID_RESOLUTION" || \
      -z "$RETURN_PERIODS_CSV" || -z "$MAX_CPUS" || \
      -z "$INTERP_DIST_FACTOR" || -z "$TRACKS" || \
      -z "$LAND_COVER" || -z "$ROUGHNESS_MAPPING" ]]; then
    echo "Missing required arguments" >&2
    usage >&2
    exit 2
fi
if [[ "$NAME" == . || "$NAME" == .. || "$NAME" == */* ]]; then
    echo "--name must be a single directory name" >&2
    exit 2
fi

IFS=',' read -r -a RETURN_PERIODS <<< "$RETURN_PERIODS_CSV"
TRACKSET_DIR="$(dirname "$TRACKS")"
if [[ "$(basename "$TRACKSET_DIR")" == "0" ]]; then
    TRACKSET_DIR="$(dirname "$TRACKSET_DIR")"
fi
TRACKSET_NAME="$(basename "$TRACKSET_DIR")"
if [[ "$TRACKSET_NAME" =~ ^source-([^_]+)_epoch-([0-9]+)_scenario-(.+)_gcm-(.+)$ ]]; then
    SOURCE="${BASH_REMATCH[1]}"
    EPOCH="${BASH_REMATCH[2]}"
    SCENARIO="${BASH_REMATCH[3]}"
    GCM="${BASH_REMATCH[4]}"
else
    echo "TRACKS does not point to a canonical trackset: $TRACKS" >&2
    exit 1
fi

STEM="${SOURCE}_${SCENARIO}_${GCM}_${EPOCH}"
REGION_DIR="$OUTPUT_DIR/$NAME"
WIND_FOOTPRINTS="$REGION_DIR/wind_footprints/$STEM.zarr"
TRACK_PLOTS="$REGION_DIR/wind_footprints/${STEM}_track-plots"
RP_DIR="$REGION_DIR/rp_maps/wind"

pixi run python scripts/trackset_to_rp_maps.py \
    "$TRACKS" \
    --land-cover "$LAND_COVER" \
    --roughness-mapping "$ROUGHNESS_MAPPING" \
    --bbox "${BBOX[@]}" \
    --grid-resolution-deg "$GRID_RESOLUTION" \
    --return-periods "${RETURN_PERIODS[@]}" \
    --source "$SOURCE" \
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
    --interp-dist-factor "$INTERP_DIST_FACTOR" \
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
