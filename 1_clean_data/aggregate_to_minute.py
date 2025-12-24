#!/usr/bin/env python3
"""
Aggregate raw swap/transfer data to interval-level (default: 1 minute).
Handles both Uniswap-only data and Uniswap+Lido combined data.
Supports variable interval lengths for chains with different trading frequencies.

Price calculation uses sqrtPriceX96 (mid price) from Uniswap V3 pool state,
which is more accurate than VWAP from swap amounts.
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from decimal import Decimal, getcontext

from utils import extract_gasprice

# Set high precision for sqrtPriceX96 calculations
getcontext().prec = 50


def sqrt_price_x96_to_price(sqrt_price_x96, invert=True):
    """
    Convert sqrtPriceX96 to actual price.

    sqrtPriceX96 = sqrt(price) * 2^96
    price = (sqrtPriceX96 / 2^96)^2 = sqrtPriceX96^2 / 2^192

    For Uniswap V3:
    - price = token1/token0

    For wstETH/ETH pool (token0=wstETH, token1=ETH):
    - raw price = ETH/wstETH
    - inverted = wstETH/ETH (what we want for signal calculation)

    Args:
        sqrt_price_x96: The sqrtPriceX96 value from the pool
        invert: If True, return 1/price (default True for wstETH/ETH)

    Returns:
        Price as float
    """
    try:
        # Use Decimal for high precision
        sqrt_price = Decimal(str(sqrt_price_x96))
        q96 = Decimal(2 ** 96)

        # price = (sqrtPriceX96 / 2^96)^2
        price = (sqrt_price / q96) ** 2

        if invert and price > 0:
            price = Decimal(1) / price

        return float(price)
    except (ValueError, ZeroDivisionError, TypeError):
        return np.nan


def process_uniswap(file_path, price_method="midprice", interval_minutes=1, invert_price=True):
    """
    Process Uniswap swaps CSV to interval-level aggregated data.

    Args:
        file_path: Path to Uniswap CSV file
        price_method: Method for price calculation:
            - "midprice": Use sqrtPriceX96 mid price (recommended)
            - "vwap": Use amount0/amount1 VWAP (legacy)
        interval_minutes: Aggregation interval in minutes (default: 1)
        invert_price: If True, invert the price (default True for wstETH/ETH)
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

    if price_method == "midprice":
        # Calculate mid price from sqrtPriceX96
        print("Using sqrtPriceX96 mid price calculation...")
        df['sqrtPriceX96'] = pd.to_numeric(df['sqrtPriceX96'], errors='coerce')
        df['mid_price'] = df['sqrtPriceX96'].apply(
            lambda x: sqrt_price_x96_to_price(x, invert=invert_price)
        )

        # Sort by timestamp to get last price in each interval
        df = df.sort_values('timestamp')

        # Aggregate: sum volumes, take last mid_price per interval
        agg = df.groupby('interval').agg({
            'amount0': 'sum',
            'amount1': 'sum',
            'amountUSD': 'sum',
            'gasprice': 'mean',
            'mid_price': 'last'  # Take the last (most recent) mid price
        }).reset_index()

        agg['uniswap_price'] = agg['mid_price']
        agg = agg.drop(columns=['mid_price'])

    else:
        # Legacy VWAP calculation
        print("Using VWAP price calculation (legacy)...")
        agg = df.groupby('interval').agg({
            'amount0': 'sum',
            'amount1': 'sum',
            'amountUSD': 'sum',
            'gasprice': 'mean'
        }).reset_index()

        # Calculate VWAP
        if invert_price:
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
  # Aggregate using mid price (recommended)
  python aggregate_to_minute.py --uniswap swaps.csv --output minute_data.csv --price_method midprice

  # Aggregate using VWAP (legacy)
  python aggregate_to_minute.py --uniswap swaps.csv --output minute_data.csv --price_method vwap

  # Aggregate to 10-minute intervals with Lido data
  python aggregate_to_minute.py --uniswap swaps.csv --lido lido.csv --output combined.csv --interval 10

  # Don't invert price (for pools where token0 is the quote currency)
  python aggregate_to_minute.py --uniswap swaps.csv --output data.csv --no-invert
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
    parser.add_argument("--price_method", type=str, default="midprice",
                        choices=["midprice", "vwap"],
                        help="Price calculation method: 'midprice' (sqrtPriceX96, recommended) or 'vwap' (amount0/amount1, legacy)")
    parser.add_argument("--no-invert", action="store_true",
                        help="Don't invert price. Default inverts for wstETH/ETH (token0/token1 -> token1/token0)")
    args = parser.parse_args()

    interval_label = f"{args.interval}-minute" if args.interval > 1 else "minute"
    invert_price = not args.no_invert

    print(f"Processing Uniswap data from: {args.uniswap}")
    print(f"Aggregation interval: {args.interval} minute(s)")
    print(f"Price method: {args.price_method}")
    print(f"Invert price: {invert_price}")
    uniswap_df = process_uniswap(args.uniswap, args.price_method, args.interval, invert_price)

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
