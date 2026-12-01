"""Generate artificial reference and market prices for the offline strategy example."""

import argparse
import csv
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo-output/prices.csv"))
    output = parser.parse_args().output
    output.parent.mkdir(exist_ok=True, parents=True)

    # Twelve days of synthetic 15-minute observations. No chain or wallet data.
    start = 1704067200
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("timestamp", "lido_price", "uniswap_price"))
        for step in range(12 * 96):
            reference = 1.1 + step * 0.0000001
            deviation = 0.0018 * math.sin(step / 11) + 0.0007 * math.cos(step / 31)
            writer.writerow((start + 900 * step, f"{reference:.9f}", f"{reference * (1 + deviation):.9f}"))
    print(f"Wrote 1,152 synthetic observations to {output}")


if __name__ == "__main__":
    main()

