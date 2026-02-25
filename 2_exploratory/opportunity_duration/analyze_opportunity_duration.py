#!/usr/bin/env python3
"""
Analyze how long trade opportunities last at different BPS thresholds.

This script:
1. Reads raw Uniswap wstETH/ETH swap data
2. Calculates mid price from sqrtPriceX96 at each swap
3. Filters to last swap per block (highest logIndex) to remove MEV
4. Fetches Lido price at each swap time (last available before swap)
5. Calculates ratio = uniswap_mid_price / lido_price
5. Computes TWAP of ratio over configurable windows (7, 14, 30 days)
6. Tracks when ratio enters/exits different BPS thresholds from TWAP
7. Calculates duration of each "opportunity period" in blocks
8. Aggregates by month: avg duration and count for each threshold

Usage:
    python analyze_opportunity_duration.py \
        --swaps data/mainnet/wsteth_eth_swaps_sorted.csv \
        --lido data/lido/lido_transfers_sorted.csv
"""

import argparse
import ast
import os
import re
from decimal import Decimal
import numpy as np
import pandas as pd


def sqrt_price_x96_to_price(sqrt_price_x96):
    """Convert sqrtPriceX96 to actual price (wstETH per ETH)."""
    try:
        sqrt_price = Decimal(str(sqrt_price_x96))
        q96 = Decimal(2 ** 96)
        price = (sqrt_price / q96) ** 2
        return float(price)
    except (ValueError, ZeroDivisionError, TypeError):
        return np.nan


def extract_block_number(transaction_str):
    """Extract block number from transaction string."""
    try:
        # Try to find blockNumber in the string
        match = re.search(r"'blockNumber':\s*'(\d+)'", str(transaction_str))
        if match:
            return int(match.group(1))
        return np.nan
    except:
        return np.nan


def load_lido_prices(lido_file):
    """Load Lido data and calculate price at each transfer event."""
    print(f"Loading Lido transfers from {lido_file}...")
    df = pd.read_csv(lido_file)

    # Convert to numeric
    df['totalPooledEther'] = pd.to_numeric(df['totalPooledEther'], errors='coerce')
    df['totalShares'] = pd.to_numeric(df['totalShares'], errors='coerce')
    df['blockTime'] = pd.to_numeric(df['blockTime'], errors='coerce')

    # Calculate lido_price = totalPooledEther / totalShares
    df['lido_price'] = df['totalPooledEther'] / df['totalShares']

    # Sort by time and keep only valid entries
    df = df[df['lido_price'].notna() & (df['lido_price'] > 0)]
    df = df.sort_values('blockTime').reset_index(drop=True)

    print(f"  Loaded {len(df):,} Lido price points")
    print(f"  Time range: {pd.to_datetime(df['blockTime'].min(), unit='s')} to {pd.to_datetime(df['blockTime'].max(), unit='s')}")
    print(f"  Price range: {df['lido_price'].min():.6f} to {df['lido_price'].max():.6f}")

    return df[['blockTime', 'lido_price']].rename(columns={'blockTime': 'timestamp'})


def get_lido_price_at_swap(swap_timestamps, lido_df):
    """Get the last available Lido price before each swap timestamp (no interpolation)."""
    lido_times = lido_df['timestamp'].values
    lido_prices = lido_df['lido_price'].values

    # Find the index of the last Lido price before each swap
    indices = np.searchsorted(lido_times, swap_timestamps, side='right') - 1
    indices = np.clip(indices, 0, len(lido_prices) - 1)

    return lido_prices[indices]


def calculate_bps_diff(ratio, twap):
    """Calculate absolute BPS difference from TWAP."""
    if twap == 0 or np.isnan(twap) or np.isnan(ratio):
        return np.nan
    return abs((ratio - twap) / twap) * 10000


def calculate_twap(df, window_seconds, current_ts, current_idx):
    """
    Calculate Time-Weighted Average Price for the window.

    TWAP = Σ(price_i × duration_i) / Σ(duration_i)
    Where duration_i is the time until the next price change.
    """
    window_start = current_ts - window_seconds

    # Get data in window (before current timestamp)
    mask = (df['timestamp'] >= window_start) & (df['timestamp'] < current_ts)
    window_df = df.loc[mask].copy()

    if len(window_df) < 10:
        return np.nan

    # Sort by timestamp
    window_df = window_df.sort_values('timestamp').reset_index(drop=True)

    # Calculate duration for each price (time until next price)
    timestamps = window_df['timestamp'].values
    ratios = window_df['ratio'].values

    # Duration is time until next swap (or end of window for last swap)
    durations = np.diff(timestamps, append=current_ts)

    # Remove outliers (1st and 99th percentile)
    valid_mask = ~np.isnan(ratios)
    if valid_mask.sum() < 10:
        return np.nan

    valid_ratios = ratios[valid_mask]
    valid_durations = durations[valid_mask]

    low = np.percentile(valid_ratios, 1)
    high = np.percentile(valid_ratios, 99)

    outlier_mask = (valid_ratios >= low) & (valid_ratios <= high)
    filtered_ratios = valid_ratios[outlier_mask]
    filtered_durations = valid_durations[outlier_mask]

    if len(filtered_ratios) == 0 or filtered_durations.sum() == 0:
        return np.nan

    # TWAP = sum(price * duration) / sum(duration)
    twap = np.sum(filtered_ratios * filtered_durations) / np.sum(filtered_durations)

    return twap


def track_opportunities(df, bps_thresholds):
    """
    Track entry/exit times for each BPS threshold.

    Returns a list of opportunity records with block-based duration.
    """
    opportunities = []

    # State tracking: for each threshold, track if we're currently in an opportunity
    # Store tuple of (entry_ts, entry_idx, entry_block)
    active_entries = {bps: None for bps in bps_thresholds}

    for i, row in df.iterrows():
        current_bps = row['bps_diff']
        current_ts = row['timestamp']
        current_block = row['block_number']

        if np.isnan(current_bps) or np.isnan(current_block):
            continue

        for bps in bps_thresholds:
            if active_entries[bps] is None:
                # Not currently in this opportunity
                if current_bps >= bps:
                    # Enter the opportunity
                    active_entries[bps] = (current_ts, i, current_block)
            else:
                # Currently in this opportunity
                if current_bps < bps:
                    # Exit the opportunity
                    entry_ts, entry_idx, entry_block = active_entries[bps]
                    exit_ts = current_ts
                    exit_idx = i
                    exit_block = current_block

                    duration_seconds = exit_ts - entry_ts
                    duration_blocks = int(exit_block - entry_block)
                    swap_count = exit_idx - entry_idx

                    opportunities.append({
                        'bps_threshold': bps,
                        'entry_ts': entry_ts,
                        'exit_ts': exit_ts,
                        'duration_seconds': duration_seconds,
                        'duration_blocks': duration_blocks,
                        'entry_block': int(entry_block),
                        'exit_block': int(exit_block),
                        'entry_idx': entry_idx,
                        'exit_idx': exit_idx,
                        'swap_count': swap_count
                    })

                    active_entries[bps] = None

    # Close any still-open opportunities at the end of data
    last_row = df.iloc[-1]
    last_ts = last_row['timestamp']
    last_idx = len(df) - 1
    last_block = last_row['block_number']

    for bps in bps_thresholds:
        if active_entries[bps] is not None:
            entry_ts, entry_idx, entry_block = active_entries[bps]
            opportunities.append({
                'bps_threshold': bps,
                'entry_ts': entry_ts,
                'exit_ts': last_ts,
                'duration_seconds': last_ts - entry_ts,
                'duration_blocks': int(last_block - entry_block),
                'entry_block': int(entry_block),
                'exit_block': int(last_block),
                'entry_idx': entry_idx,
                'exit_idx': last_idx,
                'swap_count': last_idx - entry_idx
            })

    return opportunities


def format_duration_array(bps_df):
    """
    Format duration array as d=[(swaps),(swaps),blocks,blocks]

    - 0-block signals: show swap count in parentheses, sorted ascending
    - Multi-block signals: show block count, sorted ascending
    - Order: 0-block first (by swaps), then multi-block (by blocks)
    """
    zero_block = bps_df[bps_df['duration_blocks'] == 0]['swap_count'].tolist()
    multi_block = bps_df[bps_df['duration_blocks'] > 0]['duration_blocks'].tolist()

    # Sort each group ascending
    zero_block_sorted = sorted(zero_block)
    multi_block_sorted = sorted(multi_block)

    # Format: (swaps) for 0-block, plain number for multi-block
    parts = []
    for swaps in zero_block_sorted:
        parts.append(f"({int(swaps)})")
    for blocks in multi_block_sorted:
        parts.append(str(int(blocks)))

    return ','.join(parts)


def aggregate_by_month(opportunities, bps_thresholds):
    """
    Aggregate opportunities by month.

    Returns DataFrame with months as rows and BPS thresholds as columns.
    Format: avg_blocks (count) d=[(swaps),(swaps),blocks,blocks]
    """
    if not opportunities:
        return pd.DataFrame()

    df = pd.DataFrame(opportunities)

    # Convert entry timestamp to datetime and extract year-month
    df['entry_datetime'] = pd.to_datetime(df['entry_ts'], unit='s', utc=True)
    df['year_month'] = df['entry_datetime'].dt.strftime('%Y-%m')

    # Pivot to get thresholds as columns
    result = {}
    months = sorted(df['year_month'].unique())

    for month in months:
        month_df = df[df['year_month'] == month]
        row = {'month': month}

        for bps in bps_thresholds:
            bps_df = month_df[month_df['bps_threshold'] == bps]

            if len(bps_df) == 0:
                row[f'{bps}bps'] = "- (0)"
            else:
                avg_blocks = bps_df['duration_blocks'].mean()
                cnt = len(bps_df)

                if cnt <= 20:
                    dur_str = format_duration_array(bps_df)
                    row[f'{bps}bps'] = f"{avg_blocks:.1f}b ({cnt}) d=[{dur_str}]"
                else:
                    row[f'{bps}bps'] = f"{avg_blocks:.1f}b ({cnt})"

        result[month] = row

    result_df = pd.DataFrame.from_dict(result, orient='index')
    result_df = result_df.reset_index(drop=True)

    return result_df


def analyze_window(df, window_days, bps_thresholds, output_dir):
    """Run analysis for a specific time window using TWAP."""
    print(f"\n{'='*60}")
    print(f"Analyzing {window_days}-day rolling window (TWAP)")
    print(f"{'='*60}")

    # Calculate window in seconds
    window_seconds = window_days * 24 * 60 * 60

    # Sort by timestamp and logIndex for proper ordering
    df = df.sort_values(['timestamp', 'logIndex']).reset_index(drop=True)
    print(f"Sorted by (timestamp, logIndex) for proper intra-block ordering")

    # Use last swap per block (filter MEV sandwich attacks)
    last_swap_idx = df.groupby('block_number')['logIndex'].idxmax()
    df = df.loc[last_swap_idx].reset_index(drop=True)
    print(f"Using last swap per block: {len(df):,} blocks")

    # Calculate TWAP
    print(f"Calculating {window_days}-day TWAP...")

    twaps = []
    for i, row in df.iterrows():
        current_ts = row['timestamp']
        twap = calculate_twap(df, window_seconds, current_ts, i)
        twaps.append(twap)

        if i % 50000 == 0:
            print(f"  Processed {i:,}/{len(df):,} swaps...")

    df['twap'] = twaps

    # Calculate BPS diff from TWAP
    df['bps_diff'] = df.apply(
        lambda row: calculate_bps_diff(row['ratio'], row['twap']),
        axis=1
    )

    print(f"Tracking opportunities across {len(bps_thresholds)} thresholds...")

    # Filter to rows with valid bps_diff
    valid_df = df[~df['bps_diff'].isna() & ~df['block_number'].isna()].copy()
    print(f"  Valid swaps with TWAP: {len(valid_df):,}")

    # Track opportunities
    opportunities = track_opportunities(valid_df, bps_thresholds)
    print(f"  Total opportunity periods found: {len(opportunities):,}")

    # Aggregate by month
    result_df = aggregate_by_month(opportunities, bps_thresholds)

    # Save to CSV
    output_file = os.path.join(output_dir, f"opportunity_duration_{window_days}d.csv")
    result_df.to_csv(output_file, index=False)
    print(f"  Saved: {output_file}")

    # Also save raw opportunities for debugging
    raw_file = os.path.join(output_dir, f"raw_opportunities_{window_days}d.csv")
    pd.DataFrame(opportunities).to_csv(raw_file, index=False)
    print(f"  Saved raw data: {raw_file}")

    # Print summary
    print(f"\nSummary for {window_days}d window:")
    print(f"  Date range: {result_df['month'].min()} to {result_df['month'].max()}")
    print(f"  Months covered: {len(result_df)}")

    return result_df


def main():
    parser = argparse.ArgumentParser(description="Analyze trade opportunity durations")
    parser.add_argument("--swaps", type=str,
                        default="data/mainnet/wsteth_eth_swaps_sorted.csv",
                        help="Input CSV file with raw Uniswap swap data")
    parser.add_argument("--lido", type=str,
                        default="data/lido/lido_transfers_sorted.csv",
                        help="Input CSV file with Lido transfers data")
    parser.add_argument("--output-dir", type=str,
                        default="2_exploratory/opportunity_duration",
                        help="Output directory for results")
    args = parser.parse_args()

    # BPS thresholds to analyze
    bps_thresholds = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

    # Time windows to analyze
    windows = [7, 14, 30]

    print("=" * 60)
    print("Trade Opportunity Duration Analysis (TWAP, Block-based)")
    print("=" * 60)
    print(f"Swaps: {args.swaps}")
    print(f"Lido: {args.lido}")
    print(f"Output: {args.output_dir}")
    print(f"BPS thresholds: {bps_thresholds}")
    print(f"Time windows: {windows} days")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load Lido price data
    lido_df = load_lido_prices(args.lido)

    # Load raw swap data
    print(f"\nLoading raw swap data from {args.swaps}...")
    df = pd.read_csv(args.swaps)
    print(f"  Loaded {len(df):,} swaps")

    # Extract block numbers
    print(f"Extracting block numbers...")
    df['block_number'] = df['transaction'].apply(extract_block_number)
    valid_blocks = df['block_number'].notna().sum()
    print(f"  Valid block numbers: {valid_blocks:,}/{len(df):,}")

    # Calculate mid price from sqrtPriceX96
    print(f"Calculating mid price from sqrtPriceX96...")
    df['mid_price'] = df['sqrtPriceX96'].apply(sqrt_price_x96_to_price)
    valid_prices = df['mid_price'].notna().sum()
    print(f"  Valid prices: {valid_prices:,}/{len(df):,}")

    # Get Lido price at each swap timestamp
    print(f"Getting Lido price at each swap time (last available before swap)...")
    df['lido_price'] = get_lido_price_at_swap(df['timestamp'].values, lido_df)
    print(f"  Lido price range: {df['lido_price'].min():.6f} to {df['lido_price'].max():.6f}")

    # Calculate ratio = mid_price / lido_price
    print(f"Calculating ratio (mid_price / lido_price)...")
    df['ratio'] = df['mid_price'] / df['lido_price']

    # Filter out invalid ratios
    valid_ratios = df['ratio'].notna() & (df['ratio'] > 0) & (df['ratio'] < 10)
    df = df[valid_ratios].copy()
    print(f"  Valid ratios: {len(df):,}")
    print(f"  Ratio range: {df['ratio'].min():.6f} to {df['ratio'].max():.6f}")
    print(f"  Mean ratio: {df['ratio'].mean():.6f}")
    print(f"  Median ratio: {df['ratio'].median():.6f}")

    # Run analysis for each window
    results = {}
    for window in windows:
        results[window] = analyze_window(df.copy(), window, bps_thresholds, args.output_dir)

    print(f"\n{'='*60}")
    print("Analysis complete!")
    print(f"{'='*60}")

    # Print sample output
    for window in windows:
        print(f"\n{window}d window - first 5 rows:")
        print(results[window].head().to_string())


if __name__ == "__main__":
    main()
