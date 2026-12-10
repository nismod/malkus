"""Wind thresholds for classifying tropical cyclone track intensity."""

MS_PER_KNOT = 1852 / 3600

# Minimum one-minute sustained winds, ordered by category. Category 0 is tropical storm.
SAFFIR_SIMPSON_MIN_WIND_KT = {0: 34, 1: 64, 2: 83, 3: 96, 4: 113, 5: 137}
SAFFIR_SIMPSON_MIN_WIND_MS = {
    category: speed_kt * MS_PER_KNOT
    for category, speed_kt in SAFFIR_SIMPSON_MIN_WIND_KT.items()
}
