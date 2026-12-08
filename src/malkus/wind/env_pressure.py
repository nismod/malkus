import pandas as pd

# Environmental pressure values in hPa / mbar (standard estimate of background
# pressure away from the cyclone) are taken from the AIR hurricane model, table
# 3 in Butke (2012). Available at:
# https://www.air-worldwide.com/publications/air-currents/2012/
# the-pressures-on-increased-realism-in-tropical-cyclone-wind-speeds-through-attention-to-environmental-pressure/
ENV_PRESSURE = {
    "NI": 1006.5,
    "SA": 1014.1,
    "NA": 1014.1,
    "EP": 1008.8,
    "SI": 1010.6,
    "SP": 1008.1,
    "WP": 1008.3,
}


def environmental_pressure_hpa(basin_id: str, catalogue_pressure: float) -> float:
    """Prefer the observation's pressure, falling back to its basin default."""

    return ENV_PRESSURE[basin_id] if pd.isna(catalogue_pressure) else float(catalogue_pressure)
