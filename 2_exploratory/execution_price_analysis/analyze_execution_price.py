#!/usr/bin/env python3
"""
Analyze practical execution prices after receiving trading signals.

This script analyzes what execution prices are available in block N+1 after
detecting a signal in block N. It supports two modes:

1. All swaps mode (--all-swaps): Uses all swaps in each block
   - Useful for understanding full intra-block price distribution
   - May include MEV sandwich attack artifacts

2. Block-last mode (default): Uses only the last swap per block
   - Filters out intra-block MEV sandwich attacks
   - More representative of actual executable prices
   - Uses range-based thresholds (5-10bps, 10-15bps, etc.)

Methodology:
1. Reads raw Uniswap wstETH/ETH swap data
2. Calculates mid price from sqrtPriceX96 (post-swap pool state)
3. Fetches Lido staking ratio at each swap time (last available before swap)
4. Calculates ratio = uniswap_mid_price / lido_price
5. Computes TWAP of ratio over configurable windows (7, 14, 30 days)
6. Identifies signals: when |ratio - TWAP| >= threshold bps
7. For each signal in block N, analyzes execution prices in block N+1
8. Calculates profit-relative deviation from signal

Key assumptions:
- After receiving a signal in block N, you can only execute in block N+1
- Mid price is derived from sqrtPriceX96 (post-swap pool state, direction-agnostic)
- Lido price uses last available value before swap (no interpolation)

TWAP calculation:
- Time-weighted average of ratio over rolling window
- Weight = duration until next swap (or window end for last swap)
- Outlier filtering: 1st/99th percentile of ratios excluded
- Requires minimum 10 swaps in window

Outlier handling:
- TWAP: 1st/99th percentile filtering within each window
- Block-last mode: max signal BPS filter (default 55 bps)
- Initial filter: 0 < ratio < 10

Usage:
    # Block-last mode (recommended, filters MEV):
    python analyze_execution_price.py

    # All swaps mode:
    python analyze_execution_price.py --all-swaps

    # Custom max signal BPS:
    python analyze_execution_price.py --max-signal-bps 100
"""

import argparse
import os
import re
from decimal import Decimal
import numpy as np
import pandas as pd


def sqrt_price_x96_to_price(sqrt_price_x96):
    """
    Convert sqrtPriceX96 to actual price (token1 per token0).

    sqrtPriceX96 is the sqrt of price scaled by 2^96, representing
    the pool state AFTER the swap (not the execution price).
    """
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
    """Calculate signed BPS difference from TWAP."""
    if twap == 0 or np.isnan(twap) or np.isnan(ratio):
        return np.nan
    return ((ratio - twap) / twap) * 10000


def calculate_twap(df, window_seconds, current_ts, current_idx):
    """
    Calculate Time-Weighted Average Price for the window.

    TWAP = Σ(price_i × duration_i) / Σ(duration_i)

    Where duration_i is the time until the next price change.
    For the last swap in window, duration extends to current_ts.

    Outlier filtering: Excludes ratios outside 1st/99th percentile.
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


def find_execution_prices_block_last(df, bps_ranges, max_signal_bps=55):
    """
    Find execution prices using LAST SWAP per block only.

    This filters out intra-block MEV sandwich attacks by only considering
    the final price in each block (after MEV bots have restored prices).

    Args:
        df: DataFrame with swap data including 'twap', 'bps_diff', 'block_number'
        bps_ranges: List of tuples (low, high) defining BPS ranges
        max_signal_bps: Maximum absolute BPS for signals (filters extreme outliers)

    Returns:
        List of execution records with range-based thresholds.
    """
    executions = []

    # Get last swap per block
    last_swap_idx = df.groupby('block_number')['logIndex'].idxmax()
    last_swaps = df.loc[last_swap_idx].copy()

    print(f"  Using last swap per block: {len(last_swaps):,} blocks (from {len(df):,} swaps)")

    # Create lookup for last swap by block number
    last_swap_by_block = last_swaps.set_index('block_number')

    # Get sorted list of unique blocks
    unique_blocks = sorted(last_swaps['block_number'].unique())

    print(f"  Processing {len(unique_blocks):,} blocks...")

    for i, current_block in enumerate(unique_blocks[:-1]):
        next_block = unique_blocks[i + 1]

        # Get last swap in current block (signal)
        signal_swap = last_swap_by_block.loc[current_block]
        signal_twap = signal_swap['twap']
        signal_bps = signal_swap['bps_diff']
        signal_ts = signal_swap['timestamp']

        if np.isnan(signal_twap) or np.isnan(signal_bps):
            continue

        # Skip signals that are too extreme (likely residual MEV artifacts)
        if abs(signal_bps) > max_signal_bps:
            continue

        # Get last swap in next block (execution)
        exec_swap = last_swap_by_block.loc[next_block]
        exec_ratio = exec_swap['ratio']
        exec_ts = exec_swap['timestamp']

        if np.isnan(exec_ratio):
            continue

        # Calculate BPS deviation of execution price from signal TWAP
        exec_bps_from_twap = calculate_bps_diff(exec_ratio, signal_twap)

        if np.isnan(exec_bps_from_twap):
            continue

        # Calculate profit-relative deviation
        signal_sign = np.sign(signal_bps)
        profit_diff = signal_sign * (exec_bps_from_twap - signal_bps)

        # Check each BPS range and add to appropriate bucket
        for low_bps, high_bps in bps_ranges:
            if low_bps <= abs(signal_bps) < high_bps:
                executions.append({
                    'bps_range': f'{low_bps}-{high_bps}bps',
                    'bps_low': low_bps,
                    'bps_high': high_bps,
                    'signal_block': int(current_block),
                    'exec_block': int(next_block),
                    'signal_ts': signal_ts,
                    'exec_ts': exec_ts,
                    'signal_twap': signal_twap,
                    'signal_bps_from_twap': signal_bps,
                    'exec_ratio': exec_ratio,
                    'exec_bps_from_twap': exec_bps_from_twap,
                    'profit_diff': profit_diff
                })

        if i % 10000 == 0 and i > 0:
            print(f"    Processed {i:,}/{len(unique_blocks):,} blocks...")

    return executions


def find_execution_prices_all_swaps(df, bps_thresholds):
    """
    Find execution prices using ALL swaps in each block.

    This includes all intra-block prices, which may contain MEV artifacts.
    Uses cumulative thresholds (>=5bps includes all signals >=5).

    Args:
        df: DataFrame with swap data
        bps_thresholds: List of threshold values (cumulative, not ranges)

    Returns:
        List of execution records with cumulative thresholds.
    """
    executions = []

    # Group by block number
    block_groups = df.groupby('block_number')

    # Get sorted list of unique blocks
    unique_blocks = sorted(df['block_number'].unique())

    print(f"  Using all swaps: {len(df):,} swaps across {len(unique_blocks):,} blocks")
    print(f"  Processing {len(unique_blocks):,} blocks...")

    for i, current_block in enumerate(unique_blocks[:-1]):
        next_block = unique_blocks[i + 1]

        # Get all swaps in current block
        current_swaps = block_groups.get_group(current_block)

        # Get all swaps in next block
        next_swaps = block_groups.get_group(next_block)

        if len(next_swaps) == 0:
            continue

        # For each swap in current block, check if it's a signal
        for _, signal_swap in current_swaps.iterrows():
            signal_twap = signal_swap['twap']
            signal_bps = signal_swap['bps_diff']
            signal_ts = signal_swap['timestamp']

            if np.isnan(signal_twap) or np.isnan(signal_bps):
                continue

            # Check each threshold
            for bps in bps_thresholds:
                if abs(signal_bps) >= bps:
                    # Calculate execution prices in next block
                    for _, exec_swap in next_swaps.iterrows():
                        exec_ratio = exec_swap['ratio']
                        exec_ts = exec_swap['timestamp']

                        if np.isnan(exec_ratio):
                            continue

                        exec_bps_from_twap = calculate_bps_diff(exec_ratio, signal_twap)

                        if np.isnan(exec_bps_from_twap):
                            continue

                        signal_sign = np.sign(signal_bps)
                        profit_diff = signal_sign * (exec_bps_from_twap - signal_bps)

                        executions.append({
                            'bps_threshold': bps,
                            'signal_block': int(current_block),
                            'exec_block': int(next_block),
                            'signal_ts': signal_ts,
                            'exec_ts': exec_ts,
                            'signal_twap': signal_twap,
                            'signal_bps_from_twap': signal_bps,
                            'exec_ratio': exec_ratio,
                            'exec_bps_from_twap': exec_bps_from_twap,
                            'profit_diff': profit_diff
                        })

        if i % 10000 == 0 and i > 0:
            print(f"    Processed {i:,}/{len(unique_blocks):,} blocks...")

    return executions


def aggregate_by_month_ranges(executions, bps_ranges):
    """Aggregate execution prices by month using range-based columns."""
    if not executions:
        return pd.DataFrame()

    df = pd.DataFrame(executions)
    df['signal_datetime'] = pd.to_datetime(df['signal_ts'], unit='s', utc=True)
    df['year_month'] = df['signal_datetime'].dt.strftime('%Y-%m')

    result = {}
    months = sorted(df['year_month'].unique())

    for month in months:
        month_df = df[df['year_month'] == month]
        row = {'month': month}

        for low_bps, high_bps in bps_ranges:
            range_name = f'{low_bps}-{high_bps}bps'
            range_df = month_df[month_df['bps_range'] == range_name]

            if len(range_df) == 0:
                row[range_name] = "- (0)"
            else:
                profit_diffs = range_df['profit_diff'].values
                avg = np.mean(profit_diffs)
                min_val = np.min(profit_diffs)
                p10 = np.percentile(profit_diffs, 10)
                p25 = np.percentile(profit_diffs, 25)
                median = np.percentile(profit_diffs, 50)
                p75 = np.percentile(profit_diffs, 75)
                p90 = np.percentile(profit_diffs, 90)
                max_val = np.max(profit_diffs)
                cnt = len(range_df)

                row[range_name] = (
                    f"{avg:.1f} | "
                    f"{min_val:.1f}/{p10:.1f}/{p25:.1f}/{median:.1f}/"
                    f"{p75:.1f}/{p90:.1f}/{max_val:.1f} ({cnt})"
                )

        result[month] = row

    result_df = pd.DataFrame.from_dict(result, orient='index')
    result_df = result_df.reset_index(drop=True)

    return result_df


def aggregate_by_month_thresholds(executions, bps_thresholds):
    """Aggregate execution prices by month using cumulative threshold columns."""
    if not executions:
        return pd.DataFrame()

    df = pd.DataFrame(executions)
    df['signal_datetime'] = pd.to_datetime(df['signal_ts'], unit='s', utc=True)
    df['year_month'] = df['signal_datetime'].dt.strftime('%Y-%m')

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
                profit_diffs = bps_df['profit_diff'].values
                avg = np.mean(profit_diffs)
                min_val = np.min(profit_diffs)
                p10 = np.percentile(profit_diffs, 10)
                p25 = np.percentile(profit_diffs, 25)
                median = np.percentile(profit_diffs, 50)
                p75 = np.percentile(profit_diffs, 75)
                p90 = np.percentile(profit_diffs, 90)
                max_val = np.max(profit_diffs)
                cnt = len(bps_df)

                row[f'{bps}bps'] = (
                    f"{avg:.1f} | "
                    f"{min_val:.1f}/{p10:.1f}/{p25:.1f}/{median:.1f}/"
                    f"{p75:.1f}/{p90:.1f}/{max_val:.1f} ({cnt})"
                )

        result[month] = row

    result_df = pd.DataFrame.from_dict(result, orient='index')
    result_df = result_df.reset_index(drop=True)

    return result_df


def analyze_window(df, window_days, output_dir, use_all_swaps=False,
                   bps_ranges=None, bps_thresholds=None, max_signal_bps=55):
    """Run analysis for a specific time window using TWAP."""
    mode_str = "all-swaps" if use_all_swaps else "block-last"
    print(f"\n{'='*60}")
    print(f"Analyzing {window_days}-day rolling window (TWAP, {mode_str})")
    print(f"{'='*60}")

    # Calculate window in seconds
    window_seconds = window_days * 24 * 60 * 60

    # Sort by timestamp and logIndex for proper ordering
    df = df.sort_values(['timestamp', 'logIndex']).reset_index(drop=True)
    print(f"Sorted by (timestamp, logIndex) for proper intra-block ordering")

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

    # Calculate BPS diff from TWAP (signed)
    df['bps_diff'] = df.apply(
        lambda row: calculate_bps_diff(row['ratio'], row['twap']),
        axis=1
    )

    print(f"Finding execution prices after signals...")

    # Filter to rows with valid bps_diff
    valid_df = df[~df['bps_diff'].isna() & ~df['block_number'].isna()].copy()
    print(f"  Valid swaps with TWAP: {len(valid_df):,}")

    # Find execution prices based on mode
    if use_all_swaps:
        executions = find_execution_prices_all_swaps(valid_df, bps_thresholds)
        result_df = aggregate_by_month_thresholds(executions, bps_thresholds)
        suffix = ""
    else:
        executions = find_execution_prices_block_last(valid_df, bps_ranges, max_signal_bps)
        result_df = aggregate_by_month_ranges(executions, bps_ranges)
        suffix = "_block_last"

    print(f"  Total execution opportunities found: {len(executions):,}")

    # Save to CSV
    output_file = os.path.join(output_dir, f"execution_price{suffix}_{window_days}d.csv")
    result_df.to_csv(output_file, index=False)
    print(f"  Saved: {output_file}")

    # Also save raw executions for debugging
    raw_file = os.path.join(output_dir, f"raw_executions{suffix}_{window_days}d.csv")
    pd.DataFrame(executions).to_csv(raw_file, index=False)
    print(f"  Saved raw data: {raw_file}")

    # Print summary
    if len(result_df) > 0:
        print(f"\nSummary for {window_days}d window:")
        print(f"  Date range: {result_df['month'].min()} to {result_df['month'].max()}")
        print(f"  Months covered: {len(result_df)}")

    return result_df


def main():
    parser = argparse.ArgumentParser(
        description="Analyze execution prices after signal detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Block-last mode (recommended, filters MEV):
  python analyze_execution_price.py

  # All swaps mode:
  python analyze_execution_price.py --all-swaps

  # Custom max signal BPS:
  python analyze_execution_price.py --max-signal-bps 100
        """
    )
    parser.add_argument("--swaps", type=str,
                        default="data/mainnet/wsteth_eth_swaps_sorted.csv",
                        help="Input CSV file with raw Uniswap swap data")
    parser.add_argument("--lido", type=str,
                        default="data/lido/lido_transfers_sorted.csv",
                        help="Input CSV file with Lido transfers data")
    parser.add_argument("--output-dir", type=str,
                        default="2_exploratory/execution_price_analysis",
                        help="Output directory for results")
    parser.add_argument("--all-swaps", action="store_true",
                        help="Use all swaps (not just last per block)")
    parser.add_argument("--max-signal-bps", type=float, default=55,
                        help="Maximum absolute BPS for signals in block-last mode (default: 55)")
    args = parser.parse_args()

    # Configuration based on mode
    if args.all_swaps:
        bps_thresholds = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50,
                         55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
        bps_ranges = None
        mode_name = "All Swaps"
    else:
        bps_thresholds = None
        bps_ranges = [(i, i+5) for i in range(5, 55, 5)]
        mode_name = "Block-Last"

    # Time windows to analyze
    windows = [7, 14, 30]

    print("=" * 60)
    print(f"Execution Price Analysis (TWAP, {mode_name})")
    print("=" * 60)
    print(f"Swaps: {args.swaps}")
    print(f"Lido: {args.lido}")
    print(f"Output: {args.output_dir}")
    if args.all_swaps:
        print(f"BPS thresholds: {bps_thresholds}")
    else:
        print(f"BPS ranges: {bps_ranges}")
        print(f"Max signal BPS: {args.max_signal_bps}")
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
        results[window] = analyze_window(
            df.copy(), window, args.output_dir,
            use_all_swaps=args.all_swaps,
            bps_ranges=bps_ranges,
            bps_thresholds=bps_thresholds,
            max_signal_bps=args.max_signal_bps
        )

    print(f"\n{'='*60}")
    print("Analysis complete!")
    print(f"{'='*60}")

    # Print sample output
    for window in windows:
        print(f"\n{window}d window - first 5 rows:")
        if len(results[window]) > 0:
            print(results[window].head().to_string())
        else:
            print("  No data")


if __name__ == "__main__":
    main()
