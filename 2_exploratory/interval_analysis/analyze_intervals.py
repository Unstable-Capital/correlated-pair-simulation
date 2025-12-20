#!/usr/bin/env python3
"""
Analyze interval fill rates for swap data across different chains.
Determines the minimum interval length needed to achieve a target fill rate.
"""
import argparse
import pandas as pd
import sys
from pathlib import Path


def analyze_chain(csv_path: str, chain_name: str, target_pct: float = 30.0) -> dict:
    """Analyze interval fill rates for a single chain."""
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_numeric(df['timestamp'])
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')

    total_swaps = len(df)
    date_min = df['datetime'].min()
    date_max = df['datetime'].max()
    total_days = (date_max - date_min).days

    print(f"\n{'=' * 70}")
    print(f"{chain_name.upper()}")
    print(f"{'=' * 70}")
    print(f"Total swaps: {total_swaps:,}")
    print(f"Date range: {date_min} to {date_max}")
    print(f"Total days: {total_days}")
    print()

    intervals = [1, 2, 3, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1440]

    print(f"{'Interval':<12} {'Total':<10} {'With Trades':<12} {'% Filled':<10} {'Avg Trades/Interval'}")
    print("-" * 65)

    results = []
    min_interval_for_target = None

    for interval_mins in intervals:
        interval_secs = interval_mins * 60
        df['interval'] = (df['timestamp'] // interval_secs) * interval_secs

        trades_per_interval = df.groupby('interval').size()

        min_ts = df['timestamp'].min()
        max_ts = df['timestamp'].max()
        total_intervals = (max_ts - min_ts) // interval_secs + 1

        intervals_with_trades = len(trades_per_interval)
        pct_filled = (intervals_with_trades / total_intervals) * 100
        avg_trades = total_swaps / intervals_with_trades if intervals_with_trades > 0 else 0

        results.append({
            'interval_mins': interval_mins,
            'total_intervals': int(total_intervals),
            'intervals_with_trades': intervals_with_trades,
            'pct_filled': pct_filled,
            'avg_trades': avg_trades
        })

        if min_interval_for_target is None and pct_filled >= target_pct:
            min_interval_for_target = interval_mins

        if interval_mins < 60:
            interval_label = f"{interval_mins}min"
        elif interval_mins < 1440:
            interval_label = f"{interval_mins // 60}hr"
        else:
            interval_label = "1day"

        print(f"{interval_label:<12} {int(total_intervals):<10} {intervals_with_trades:<12} {pct_filled:<10.1f} {avg_trades:.1f}")

    print()
    if min_interval_for_target:
        if min_interval_for_target < 60:
            label = f"{min_interval_for_target}min"
        else:
            label = f"{min_interval_for_target // 60}hr"
        target_result = next(r for r in results if r['interval_mins'] == min_interval_for_target)
        print(f"Minimum interval with >={target_pct:.0f}% filled: {label} ({target_result['pct_filled']:.1f}%)")
    else:
        print(f"No interval achieves >={target_pct:.0f}% fill rate")

    return {
        'chain': chain_name,
        'total_swaps': total_swaps,
        'total_days': total_days,
        'date_range': f"{date_min.strftime('%Y-%m-%d')} to {date_max.strftime('%Y-%m-%d')}",
        'min_interval_for_target': min_interval_for_target,
        'intervals': results
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyze interval fill rates for swap data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a single CSV file
  python analyze_intervals.py --csv data/base/wsteth_eth_swaps_sorted.csv --name Base

  # Analyze all chains with default paths
  python analyze_intervals.py --all

  # Use different target fill rate
  python analyze_intervals.py --all --target 50
        """
    )
    parser.add_argument("--csv", type=str, help="Path to swap CSV file")
    parser.add_argument("--name", type=str, default="Chain", help="Chain name for display")
    parser.add_argument("--all", action="store_true", help="Analyze all chains (base, arbitrum, mainnet)")
    parser.add_argument("--target", type=float, default=30.0, help="Target fill rate percentage (default: 30)")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory (default: data)")

    args = parser.parse_args()

    if not args.csv and not args.all:
        parser.error("Either --csv or --all is required")

    results = []

    if args.all:
        data_dir = Path(args.data_dir)
        chains = [
            ("base", data_dir / "base" / "wsteth_eth_swaps_sorted.csv"),
            ("arbitrum", data_dir / "arbitrum" / "wsteth_eth_swaps_sorted.csv"),
            ("mainnet", data_dir / "mainnet" / "wsteth_eth_swaps_sorted.csv"),
        ]
        for chain_name, csv_path in chains:
            if csv_path.exists():
                result = analyze_chain(str(csv_path), chain_name, args.target)
                results.append(result)
            else:
                print(f"\nWarning: {csv_path} not found, skipping {chain_name}")
    else:
        result = analyze_chain(args.csv, args.name, args.target)
        results.append(result)

    # Print summary comparison if multiple chains
    if len(results) > 1:
        print(f"\n{'=' * 70}")
        print("SUMMARY COMPARISON")
        print(f"{'=' * 70}")
        print(f"\n{'Chain':<12} {'Swaps':<12} {'Days':<8} {'Min Interval >={:.0f}%':<20} {'1-min Fill'}".format(args.target))
        print("-" * 70)
        for r in results:
            min_int = r['min_interval_for_target']
            if min_int is None:
                min_label = "N/A"
            elif min_int < 60:
                min_label = f"{min_int}min"
            else:
                min_label = f"{min_int // 60}hr"

            one_min_fill = next((i['pct_filled'] for i in r['intervals'] if i['interval_mins'] == 1), 0)
            print(f"{r['chain']:<12} {r['total_swaps']:<12,} {r['total_days']:<8} {min_label:<20} {one_min_fill:.1f}%")


if __name__ == "__main__":
    main()
