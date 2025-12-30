#!/usr/bin/env python3
"""
Analyze signal reversion: how long does a signal take to revert to TWAP.

Signal definition:
- Absolute BPS difference from TWAP using uniswap/lido ratio
- TWAP calculated using last price per block with 1/99 percentile filtering
- Signals are counted as PERIODS (not individual blocks)
  - Entry = when price crosses INTO the BPS range
  - Exit = when price crosses OUT of the BPS range

Analysis:
- BPS ranges: 5-10, 10-15, ..., 50-55 bps
- One CSV per BPS range, each row is a month
- TWAP windows: 7, 14, 30 days

Columns per CSV:
- num_signals: count of signal periods in this range
- signal_bps_p{10,25,50,75,90}: percentiles of entry signal bps diff from TWAP
- exec_bps_p{10,25,50,75,90}: percentiles of execution bps (1 block after entry)
- blocks_to_revert_p{10,25,50,75,90}: percentiles of blocks until mean reversion
- return_bps_p{10,25,50,75,90}: percentiles of return (using raw uniswap price)
- median_return: formula showing median return - borrowing cost

Key methodology notes:
- Signal detection uses uniswap/lido ratio
- Return calculation uses raw uniswap price (NOT ratio)
- Mean reversion = when ratio crosses back through TWAP (bps crosses 0)
- TWAP is recalculated at each block (rolling window)
"""

import argparse
import os
import re
from decimal import Decimal
import numpy as np
import pandas as pd


def sqrt_price_x96_to_price(sqrt_price_x96):
    """Convert sqrtPriceX96 to actual price."""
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
    df['totalPooledEther'] = pd.to_numeric(df['totalPooledEther'], errors='coerce')
    df['totalShares'] = pd.to_numeric(df['totalShares'], errors='coerce')
    df['blockTime'] = pd.to_numeric(df['blockTime'], errors='coerce')
    df['lido_price'] = df['totalPooledEther'] / df['totalShares']
    df = df[df['lido_price'].notna() & (df['lido_price'] > 0)]
    df = df.sort_values('blockTime').reset_index(drop=True)
    print(f"  Loaded {len(df):,} Lido price points")
    return df[['blockTime', 'lido_price']].rename(columns={'blockTime': 'timestamp'})


def get_lido_price_at_swap(swap_timestamps, lido_df):
    """Get the last available Lido price before each swap timestamp."""
    lido_times = lido_df['timestamp'].values
    lido_prices = lido_df['lido_price'].values
    indices = np.searchsorted(lido_times, swap_timestamps, side='right') - 1
    indices = np.clip(indices, 0, len(lido_prices) - 1)
    return lido_prices[indices]


def calculate_bps_diff(ratio, twap):
    """Calculate signed BPS difference from TWAP."""
    if twap == 0 or np.isnan(twap) or np.isnan(ratio):
        return np.nan
    return ((ratio - twap) / twap) * 10000


def calculate_rolling_twap(df, window_seconds):
    """Calculate rolling TWAP for all rows with 1/99 percentile filtering."""
    print(f"  Calculating TWAP with {window_seconds // 86400}d window...")

    twaps = []
    timestamps = df['timestamp'].values
    ratios = df['ratio'].values

    for i in range(len(df)):
        current_ts = timestamps[i]
        window_start = current_ts - window_seconds

        mask = (timestamps >= window_start) & (timestamps < current_ts)
        window_ratios = ratios[mask]
        window_ts = timestamps[mask]

        if len(window_ratios) < 10:
            twaps.append(np.nan)
            continue

        durations = np.diff(window_ts, append=current_ts)

        valid_mask = ~np.isnan(window_ratios)
        if valid_mask.sum() < 10:
            twaps.append(np.nan)
            continue

        valid_ratios = window_ratios[valid_mask]
        valid_durations = durations[valid_mask]

        # 1/99 percentile filtering
        low = np.percentile(valid_ratios, 1)
        high = np.percentile(valid_ratios, 99)

        outlier_mask = (valid_ratios >= low) & (valid_ratios <= high)
        filtered_ratios = valid_ratios[outlier_mask]
        filtered_durations = valid_durations[outlier_mask]

        if len(filtered_ratios) == 0 or filtered_durations.sum() == 0:
            twaps.append(np.nan)
            continue

        twap = np.sum(filtered_ratios * filtered_durations) / np.sum(filtered_durations)
        twaps.append(twap)

        if i % 50000 == 0 and i > 0:
            print(f"    Processed {i:,}/{len(df):,}...")

    return np.array(twaps)


def find_mean_reversion_from_entry(entry_idx, block_df, unique_blocks,
                                   signal_sign):
    """
    Find when price reverts to TWAP (bps crosses through 0) starting from entry.

    Args:
        entry_idx: Index in unique_blocks where signal period started
        block_df: DataFrame indexed by block_number
        unique_blocks: Sorted list of block numbers
        signal_sign: +1 if signal was above TWAP, -1 if below

    Returns:
        (blocks_to_revert, exit_block, exit_price) or (None, None, None) if no reversion
    """
    for i in range(entry_idx + 1, len(unique_blocks)):
        current_block = unique_blocks[i]

        if current_block not in block_df.index:
            continue

        row = block_df.loc[current_block]
        current_bps = row.get('bps_diff', np.nan)

        if np.isnan(current_bps):
            continue

        # Mean reversion: bps diff crosses zero
        # For positive signal (above TWAP), reversion when bps <= 0
        # For negative signal (below TWAP), reversion when bps >= 0
        if signal_sign > 0 and current_bps <= 0:
            return i - entry_idx, current_block, row.get('mid_price', np.nan)
        elif signal_sign < 0 and current_bps >= 0:
            return i - entry_idx, current_block, row.get('mid_price', np.nan)

    return None, None, None


def track_signal_periods(block_df, unique_blocks, bps_ranges):
    """
    Track signal periods for all BPS ranges.

    A signal period starts when |bps_diff| enters a range and ends when it exits.
    This matches the methodology of opportunity_duration.py.

    Returns dict mapping (bps_low, bps_high) to list of period records.
    """
    # State tracking: for each range, track if we're currently in a period
    # Store (entry_idx, entry_block, entry_bps, signal_sign)
    active_periods = {r: None for r in bps_ranges}
    all_records = {r: [] for r in bps_ranges}

    block_to_idx = {b: i for i, b in enumerate(unique_blocks)}

    for i, block in enumerate(unique_blocks):
        if block not in block_df.index:
            continue

        row = block_df.loc[block]
        bps_diff = row.get('bps_diff', np.nan)
        abs_bps = abs(bps_diff) if not np.isnan(bps_diff) else np.nan

        if np.isnan(abs_bps):
            continue

        for (bps_low, bps_high) in bps_ranges:
            in_range = bps_low <= abs_bps < bps_high

            if active_periods[(bps_low, bps_high)] is None:
                # Not currently in a period
                if in_range:
                    # Enter the period
                    signal_sign = np.sign(bps_diff)
                    active_periods[(bps_low, bps_high)] = (i, block, bps_diff, signal_sign)
            else:
                # Currently in a period
                if not in_range:
                    # Exit the period - record it
                    entry_idx, entry_block, entry_bps, signal_sign = active_periods[(bps_low, bps_high)]

                    # Get entry row data
                    entry_row = block_df.loc[entry_block]
                    entry_ts = entry_row.get('timestamp', np.nan)
                    entry_twap = entry_row.get('twap', np.nan)

                    # Get execution price (block after entry)
                    exec_bps = np.nan
                    exec_mid_price = np.nan
                    if entry_idx + 1 < len(unique_blocks):
                        exec_block = unique_blocks[entry_idx + 1]
                        if exec_block in block_df.index:
                            exec_row = block_df.loc[exec_block]
                            exec_ratio = exec_row.get('ratio', np.nan)
                            exec_mid_price = exec_row.get('mid_price', np.nan)
                            if not np.isnan(exec_ratio) and not np.isnan(entry_twap):
                                exec_bps = calculate_bps_diff(exec_ratio, entry_twap)

                    # Find mean reversion (from execution block, not entry)
                    # No limit on blocks - search until end of data
                    blocks_to_revert = None
                    exit_price = np.nan
                    if entry_idx + 1 < len(unique_blocks):
                        blocks_to_revert, revert_block, exit_price = find_mean_reversion_from_entry(
                            entry_idx + 1,  # Start from execution block
                            block_df,
                            unique_blocks,
                            signal_sign
                        )

                    # Calculate return using raw uniswap price
                    return_bps = np.nan
                    if blocks_to_revert is not None and not np.isnan(exit_price) and not np.isnan(exec_mid_price):
                        price_change_bps = ((exit_price - exec_mid_price) / exec_mid_price) * 10000
                        # For positive signal (short), profit when price goes down
                        # For negative signal (long), profit when price goes up
                        return_bps = -signal_sign * price_change_bps

                    all_records[(bps_low, bps_high)].append({
                        'entry_block': entry_block,
                        'entry_ts': entry_ts,
                        'signal_bps': entry_bps,
                        'abs_signal_bps': abs(entry_bps),
                        'exec_bps': exec_bps,
                        'abs_exec_bps': abs(exec_bps) if not np.isnan(exec_bps) else np.nan,
                        'blocks_to_revert': blocks_to_revert,
                        'return_bps': return_bps,
                        'exec_mid_price': exec_mid_price,
                        'exit_price': exit_price,
                        'signal_sign': signal_sign,
                    })

                    active_periods[(bps_low, bps_high)] = None

    return all_records


def aggregate_monthly(records, bps_low, bps_high):
    """Aggregate signal period records by month with percentile statistics."""
    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df['datetime'] = pd.to_datetime(df['entry_ts'], unit='s', utc=True)
    df['year_month'] = df['datetime'].dt.strftime('%Y-%m')

    # Constants for borrowing cost calculation
    BLOCKS_PER_YEAR = 7200 * 365  # ~2,628,000 blocks
    APY = 0.02  # 2% annual
    LEVERAGE = 10

    rows = []
    months = sorted(df['year_month'].unique())

    for month in months:
        month_df = df[df['year_month'] == month]

        row = {
            'month': month,
            'num_signals': len(month_df),
        }

        # Signal BPS percentiles (using absolute value for magnitude)
        signal_bps = month_df['abs_signal_bps'].dropna().values
        for p in [10, 25, 50, 75, 90]:
            row[f'signal_bps_p{p}'] = np.percentile(signal_bps, p) if len(signal_bps) > 0 else np.nan

        # Execution BPS percentiles (absolute value)
        exec_bps = month_df['abs_exec_bps'].dropna().values
        for p in [10, 25, 50, 75, 90]:
            row[f'exec_bps_p{p}'] = np.percentile(exec_bps, p) if len(exec_bps) > 0 else np.nan

        # Blocks to revert percentiles
        blocks = month_df['blocks_to_revert'].dropna().values
        for p in [10, 25, 50, 75, 90]:
            row[f'blocks_to_revert_p{p}'] = np.percentile(blocks, p) if len(blocks) > 0 else np.nan

        # Return BPS percentiles
        returns = month_df['return_bps'].dropna().values
        for p in [10, 25, 50, 75, 90]:
            row[f'return_bps_p{p}'] = np.percentile(returns, p) if len(returns) > 0 else np.nan

        # Median return calculation with borrowing cost
        median_return = row.get('return_bps_p50', np.nan)
        median_blocks = row.get('blocks_to_revert_p50', np.nan)

        if not np.isnan(median_return) and not np.isnan(median_blocks):
            # Borrowing cost in BPS = (blocks / blocks_per_year) * APY * leverage * 10000
            borrowing_cost_bps = (median_blocks / BLOCKS_PER_YEAR) * APY * LEVERAGE * 10000
            net_return = median_return - borrowing_cost_bps
            row['median_return_formula'] = (
                f"{median_return:.2f} - ({median_blocks:.0f}/{BLOCKS_PER_YEAR}*{APY}*{LEVERAGE}*10000) = "
                f"{median_return:.2f} - {borrowing_cost_bps:.4f} = {net_return:.2f} bps"
            )
            row['median_net_return_bps'] = net_return
        else:
            row['median_return_formula'] = "N/A"
            row['median_net_return_bps'] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def run_analysis(block_df, unique_blocks, window_days, bps_ranges, output_dir):
    """Run analysis for a specific TWAP window."""
    print(f"\n{'='*60}")
    print(f"Analyzing {window_days}d TWAP window")
    print(f"{'='*60}")

    # Calculate TWAP for this window
    window_seconds = window_days * 24 * 60 * 60

    print(f"  Calculating {window_days}d TWAP...")
    block_df = block_df.copy()
    block_df['twap'] = calculate_rolling_twap(block_df, window_seconds)
    block_df['bps_diff'] = block_df.apply(
        lambda r: calculate_bps_diff(r['ratio'], r['twap']), axis=1
    )

    # Set block as index
    block_df = block_df.set_index('block_number')

    valid_count = (~block_df['bps_diff'].isna()).sum()
    print(f"  Valid blocks with TWAP: {valid_count:,}")

    # Track signal periods for all ranges at once
    print(f"  Tracking signal periods...")
    all_records = track_signal_periods(block_df, unique_blocks, bps_ranges)

    # Process each BPS range
    results = {}
    for bps_low, bps_high in bps_ranges:
        records = all_records[(bps_low, bps_high)]
        print(f"    {bps_low}-{bps_high}bps: {len(records):,} periods")

        # Aggregate by month
        monthly_df = aggregate_monthly(records, bps_low, bps_high)

        # Save CSV
        output_file = os.path.join(
            output_dir,
            f"signal_reversion_{window_days}d_{bps_low}_{bps_high}bps.csv"
        )
        monthly_df.to_csv(output_file, index=False)
        print(f"      Saved: {output_file}")

        # Save raw data
        if records:
            raw_file = os.path.join(
                output_dir,
                f"raw_signals_{window_days}d_{bps_low}_{bps_high}bps.csv"
            )
            pd.DataFrame(records).to_csv(raw_file, index=False)

        results[(bps_low, bps_high)] = monthly_df

    return results


def main():
    parser = argparse.ArgumentParser(description="Analyze signal reversion timing and returns")
    parser.add_argument("--swaps", type=str,
                        default="data/mainnet/wsteth_eth_swaps_sorted.csv",
                        help="Input CSV file with raw Uniswap swap data")
    parser.add_argument("--lido", type=str,
                        default="data/lido/lido_transfers_sorted.csv",
                        help="Input CSV file with Lido transfers data")
    parser.add_argument("--output-dir", type=str,
                        default="2_exploratory/execution_price_analysis",
                        help="Output directory for results")
    args = parser.parse_args()

    # BPS ranges: 5-10, 10-15, ..., 50-55
    bps_ranges = [(i, i + 5) for i in range(5, 55, 5)]

    # Time windows to analyze
    windows = [7, 14, 30]

    print("=" * 60)
    print("Signal Reversion Analysis (Period-based)")
    print("=" * 60)
    print(f"BPS ranges: {bps_ranges}")
    print(f"TWAP windows: {windows} days")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    lido_df = load_lido_prices(args.lido)

    print(f"\nLoading swap data from {args.swaps}...")
    df = pd.read_csv(args.swaps)
    print(f"  Loaded {len(df):,} swaps")

    # Process data
    print(f"Extracting block numbers...")
    df['block_number'] = df['transaction'].apply(extract_block_number)

    print(f"Calculating mid price from sqrtPriceX96...")
    df['mid_price'] = df['sqrtPriceX96'].apply(sqrt_price_x96_to_price)

    print(f"Getting Lido price at each swap time...")
    df['lido_price'] = get_lido_price_at_swap(df['timestamp'].values, lido_df)

    print(f"Calculating ratio (mid_price / lido_price)...")
    df['ratio'] = df['mid_price'] / df['lido_price']

    # Filter invalid
    df = df[(df['ratio'] > 0) & (df['ratio'] < 10) & df['block_number'].notna()].copy()
    df = df.sort_values(['timestamp', 'logIndex']).reset_index(drop=True)
    print(f"  Valid swaps: {len(df):,}")

    # Get last swap per block (filter MEV)
    print(f"\nUsing last swap per block...")
    last_swap_idx = df.groupby('block_number')['logIndex'].idxmax()
    block_df = df.loc[last_swap_idx].copy()
    block_df = block_df.sort_values('block_number').reset_index(drop=True)
    print(f"  Blocks with swaps: {len(block_df):,}")

    unique_blocks = sorted(block_df['block_number'].unique())

    # Run analysis for each window
    all_results = {}
    for window in windows:
        all_results[window] = run_analysis(
            block_df.copy(), unique_blocks, window, bps_ranges, args.output_dir
        )

    print(f"\n{'='*60}")
    print("Analysis Complete!")
    print(f"{'='*60}")

    # Print summary for each window
    for window in windows:
        print(f"\n=== {window}d TWAP Window ===")
        for (bps_low, bps_high), df_result in all_results[window].items():
            if len(df_result) > 0:
                total_signals = df_result['num_signals'].sum()
                avg_signals = df_result['num_signals'].mean()
                avg_blocks = df_result['blocks_to_revert_p50'].mean()
                avg_return = df_result['return_bps_p50'].mean()
                print(f"  {bps_low}-{bps_high}bps: {total_signals:.0f} total, "
                      f"{avg_signals:.1f}/mo, {avg_blocks:.0f} blocks, {avg_return:.2f} bps return")


if __name__ == "__main__":
    main()
