"""Plot airport calibration diagnostics, optionally running sensitivity fits."""

import argparse
import logging
from pathlib import Path

from malkus.calibration.diagnostics import run_sensitivity
from malkus.calibration.plots import make_plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration_dir", type=Path)
    parser.add_argument("--run-sensitivity", action="store_true", help="Run distance, window, paired-count and Huber checks before plotting")
    parser.add_argument("--case-dir", type=Path, help="Primary case (default: calibration_dir)")
    parser.add_argument("--plots", nargs="+", type=int, choices=[2, 3, 4, 5, 7, 8, 9, 10],
                        help="Plot numbers to regenerate (default: all, including individual station-event figures)")
    parser.add_argument("--station-events", action="store_true",
                        help="Regenerate individual station-event figures; combine with --plots to also select numbered plots")
    parser.add_argument("--output-dir", type=Path, help="Plot destination (default: calibration_dir)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.run_sensitivity:
        run_sensitivity(args.calibration_dir)
    make_plots(args.calibration_dir, case_dir=args.case_dir, output_dir=args.output_dir,
               plot_types=args.plots, station_events=args.station_events)


if __name__ == "__main__":
    main()
