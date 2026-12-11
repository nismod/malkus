"""Build the bundled ICAO country lookup from the OurAirports CSVs."""

import argparse
from pathlib import Path

import pandas as pd


SOURCE = "https://davidmegginson.github.io/ourairports-data"
OUTPUT = Path(__file__).resolve().parents[1] / "src/malkus/calibration/airport_countries.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--airports", default=f"{SOURCE}/airports.csv")
    parser.add_argument("--countries", default=f"{SOURCE}/countries.csv")
    args = parser.parse_args()

    airports = pd.read_csv(args.airports, usecols=["icao_code", "gps_code", "iso_country"], keep_default_na=False)
    countries = pd.read_csv(args.countries, usecols=["code", "name"], keep_default_na=False).set_index("code").name

    def lookup(column):
        records = airports.loc[airports[column].str.fullmatch("[A-Z]{4}"), [column, "iso_country"]]
        grouped = records.groupby(column).iso_country
        # Codes assigned to different countries are ambiguous.
        return grouped.first().loc[grouped.nunique().eq(1)].map(countries).dropna()

    names = lookup("icao_code").combine_first(lookup("gps_code")).sort_index()
    with OUTPUT.open("w", encoding="utf-8", newline="") as file:
        file.write("# Public domain data from OurAirports: https://ourairports.com/data/\n"
                   f"# Sources: {SOURCE}/airports.csv and {SOURCE}/countries.csv\n"
                   "# Rebuild with scripts/build_airport_country_lookup.py. ICAO takes precedence over GPS.\n")
        names.to_csv(file, index_label="icao", header=["country"], lineterminator="\n")


if __name__ == "__main__":
    main()
