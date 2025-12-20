#!/usr/bin/env python3
"""
Aggregate raw swap/transfer data to interval-level (default: 1 minute).
Handles both Uniswap-only data and Uniswap+Lido combined data.
Supports variable interval lengths for chains with different trading frequencies.
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

from utils import extract_gasprice


def process_uniswap(file_path, price_formula="amount0/amount1", interval_minutes=1):
    """
    Process Uniswap swaps CSV to interval-level aggregated data.

    Args:
        file_path: Path to Uniswap CSV file
        price_formula: Formula for price calculation. Options:
            - "amount0/amount1": price = amount0 / amount1 (default)
            - "amount1/amount0": price = amount1 / amount0
        interval_minutes: Aggregation interval in minutes (default: 1)
    """
    df = pd.read_csv(file_path)
    interval_seconds = interval_minutes * 60

    # Convert the timestamp field to integer.
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce').astype(int)

    # Create an "interval" column by flooring the timestamp to the nearest interval.
    df['interval'] = (df['timestamp'] // interval_seconds) * interval_seconds

    # Extract gasprice from the "transaction" column.
    df['gasprice'] = df['transaction'].apply(extract_gasprice)

    # Convert amount0 and amount1 to numeric and take the absolute value.
    df['amount0'] = pd.to_numeric(df['amount0'], errors='coerce').abs()
    df['amount1'] = pd.to_numeric(df['amount1'], errors='coerce').abs()

    # Group by interval and aggregate.
    agg = df.groupby('interval').agg({
        'amount0': 'sum',
        'amount1': 'sum',
        'amountUSD': 'sum',
        'gasprice': 'mean'
    }).reset_index()

    # Calculate uniswap_price based on formula.
    if price_formula == "amount0/amount1":
        agg['uniswap_price'] = agg['amount0'] / agg['amount1']
    else:
        agg['uniswap_price'] = agg['amount1'] / agg['amount0']

    # Convert the interval (Unix timestamp) into a datetime index.
    agg['datetime'] = pd.to_datetime(agg['interval'], unit='s')
    agg.set_index('datetime', inplace=True)

    # Create a complete date range for every interval.
    start = agg.index.min()
    end = agg.index.max()
    freq = f'{interval_minutes}min' if interval_minutes > 1 else 'min'
    all_intervals = pd.date_range(start=start, end=end, freq=freq)

    # Reindex to ensure every interval is represented.
    agg = agg.reindex(all_intervals)

    # For intervals with no transactions, set aggregated volumes to 0.
    agg['amount0'] = agg['amount0'].fillna(0)
    agg['amount1'] = agg['amount1'].fillna(0)
    agg['amountUSD'] = agg['amountUSD'].fillna(0)

    # For uniswap_price and gasprice, forward-fill missing values.
    agg['uniswap_price'] = agg['uniswap_price'].ffill()
    agg['gasprice'] = agg['gasprice'].ffill()

    # Create a "timestamp" column (interval-level Unix timestamp) from the index.
    agg['timestamp'] = agg.index.astype(np.int64) // 10**9

    # Keep and rename the desired columns.
    uniswap_df = agg[['timestamp', 'uniswap_price', 'amount0', 'amount1', 'amountUSD', 'gasprice']] \
        .rename(columns={
            'amount0': 'uniswap_amount0',
            'amount1': 'uniswap_amount1',
            'amountUSD': 'uniswap_amountUSD',
            'gasprice': 'uniswap_gasprice'
        }).reset_index(drop=True)

    return uniswap_df


def process_lido(file_path, interval_minutes=1):
    """
    Process Lido transfers CSV to interval-level aggregated data.

    Args:
        file_path: Path to Lido transfers CSV file
        interval_minutes: Aggregation interval in minutes (default: 1)
    """
    df = pd.read_csv(file_path)
    interval_seconds = interval_minutes * 60

    # Convert blockTime to integer.
    df['blockTime'] = pd.to_numeric(df['blockTime'], errors='coerce').astype(int)

    # Create an "interval" column by flooring blockTime.
    df['interval'] = (df['blockTime'] // interval_seconds) * interval_seconds

    # Convert totalPooledEther and totalShares to numeric values.
    df['totalPooledEther'] = pd.to_numeric(df['totalPooledEther'], errors='coerce')
    df['totalShares'] = pd.to_numeric(df['totalShares'], errors='coerce')

    # Compute lido_price as totalPooledEther/totalShares.
    df['lido_price'] = df['totalPooledEther'] / df['totalShares']

    # For each interval, take the last lido_price (assuming data is sorted by blockTime).
    agg = df.sort_values('blockTime').groupby('interval').agg({'lido_price': 'last'}).reset_index()

    # Convert the interval to a datetime index.
    agg['datetime'] = pd.to_datetime(agg['interval'], unit='s')
    agg.set_index('datetime', inplace=True)

    # Create a complete interval-level date range.
    start = agg.index.min()
    end = agg.index.max()
    freq = f'{interval_minutes}min' if interval_minutes > 1 else 'min'
    all_intervals = pd.date_range(start=start, end=end, freq=freq)
    agg = agg.reindex(all_intervals)

    # Forward-fill missing lido_price values.
    agg['lido_price'] = agg['lido_price'].ffill()
    agg['timestamp'] = agg.index.astype(np.int64) // 10**9

    lido_df = agg[['timestamp', 'lido_price']].reset_index(drop=True)
    return lido_df


def merge_uniswap_lido(uniswap_df, lido_df):
    """
    Merge Uniswap and Lido dataframes on timestamp.
    Returns the intersection of their time ranges.
    """
    # Determine the overlapping time interval.
    start_ts = max(uniswap_df['timestamp'].min(), lido_df['timestamp'].min())
    end_ts = min(uniswap_df['timestamp'].max(), lido_df['timestamp'].max())

    # Filter both dataframes to the intersection of their timestamp ranges.
    uniswap_df = uniswap_df[(uniswap_df['timestamp'] >= start_ts) & (uniswap_df['timestamp'] <= end_ts)]
    lido_df = lido_df[(lido_df['timestamp'] >= start_ts) & (lido_df['timestamp'] <= end_ts)]

    # Merge the two dataframes on the "timestamp" column.
    merged = pd.merge(uniswap_df, lido_df, on='timestamp', how='inner')
    merged.sort_values('timestamp', inplace=True)

    return merged


def main():
    parser = argparse.ArgumentParser(
        description="Process swap/transfer data to create interval-level aggregated data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Aggregate to 1-minute intervals (default)
  python aggregate_to_minute.py --uniswap swaps.csv --output minute_data.csv

  # Aggregate to 5-minute intervals (for less active pools)
  python aggregate_to_minute.py --uniswap swaps.csv --output 5min_data.csv --interval 5

  # Aggregate with Lido data for wstETH/ETH
  python aggregate_to_minute.py --uniswap swaps.csv --lido lido.csv --output combined.csv --interval 10
        """
    )
    parser.add_argument("--uniswap", type=str, required=True,
                        help="Path to Uniswap swaps CSV file")
    parser.add_argument("--lido", type=str,
                        help="Path to Lido transfers CSV file (optional, for wstETH/ETH)")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to save the output CSV file")
    parser.add_argument("--interval", type=int, default=1,
                        help="Aggregation interval in minutes (default: 1)")
    parser.add_argument("--price_formula", type=str, default="amount0/amount1",
                        choices=["amount0/amount1", "amount1/amount0"],
                        help="Formula for price calculation")
    args = parser.parse_args()

    interval_label = f"{args.interval}-minute" if args.interval > 1 else "minute"
    print(f"Processing Uniswap data from: {args.uniswap}")
    print(f"Aggregation interval: {args.interval} minute(s)")
    uniswap_df = process_uniswap(args.uniswap, args.price_formula, args.interval)

    if args.lido:
        print(f"Processing Lido data from: {args.lido}")
        lido_df = process_lido(args.lido, args.interval)

        print("Merging Uniswap and Lido data...")
        merged = merge_uniswap_lido(uniswap_df, lido_df)
        merged.to_csv(args.output, index=False)
        print(f"Combined {interval_label}-level data saved to: {args.output}")
        print(f"Total intervals: {len(merged):,}")
        print(f"First few rows:")
        print(merged.head())
    else:
        uniswap_df.to_csv(args.output, index=False)
        print(f"Uniswap {interval_label}-level data saved to: {args.output}")
        print(f"Total intervals: {len(uniswap_df):,}")
        print(f"First few rows:")
        print(uniswap_df.head())


if __name__ == "__main__":
    main()
