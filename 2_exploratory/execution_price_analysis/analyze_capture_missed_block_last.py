#!/usr/bin/env python3
"""
Analyze capture efficiency and missed opportunities using BLOCK-LAST execution prices.

Data source: Raw Uniswap swap data, using LAST SWAP per block only.
This filters out intra-block MEV sandwich attacks.

Key methodology:
- TWAP: Time-weighted average of ratio over rolling window
  Each price weighted by duration until next swap (empty blocks extend duration)
- Percentile threshold: TIME-WEIGHTED percentile of |bps_diff|
  Each |bps_diff| weighted by duration, same as TWAP
- Signal: |bps_diff from TWAP| > time-weighted percentile threshold
- Entry execution: last swap of block N+1 (after signal in block N)
- Max execution: last swap of block after max signal in period
- All bps calculations use execution at block N+1, not signal block

Inside Period (Capture):
- Signal detected when |bps_diff| > threshold
- entry_exec_bps: execution bps at block N+1 after entry signal
- max_exec_bps: execution bps at block N+1 after max signal
- capture_rate = entry_exec_bps / max_exec_bps

Outside Period (Missed):
- Periods when |bps_diff| < threshold
- max_signal_bps: the maximum |bps_diff| during the period
- max_exec_bps: execution bps at block N+1 after max signal (comparable to inside)

Warm-up: Only at start of data (need enough time history for rolling window).
Monthly aggregation: Periods assigned to month by start_ts (start block timestamp).

Output:
- Monthly aggregation with each month as a row
- 6 files: 2 percentile pairs (95, 98) × 3 TWAP windows (7, 14, 30 days)

Usage:
    python analyze_capture_missed_block_last.py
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
    """Calculate rolling TWAP for all rows."""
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


def calculate_rolling_percentile_threshold(block_df, window_seconds, percentile):
    """
    Calculate TIME-WEIGHTED rolling percentile threshold of |bps_diff|.

    Each block's |bps_diff| is weighted by duration until next swap,
    similar to TWAP calculation. This ensures that prices persisting
    over empty blocks are properly weighted.

    Args:
        block_df: DataFrame with block-level data (last swap per block)
        window_seconds: Time window in seconds
        percentile: Percentile value (e.g., 95 for 95th percentile)

    Returns:
        Array of threshold values for each block
    """
    abs_bps = block_df['abs_bps_diff'].values
    timestamps = block_df['timestamp'].values
    thresholds = []

    for i in range(len(block_df)):
        current_ts = timestamps[i]
        window_start = current_ts - window_seconds

        # Get data in window (before current timestamp)
        mask = (timestamps >= window_start) & (timestamps < current_ts)
        window_abs_bps = abs_bps[mask]
        window_ts = timestamps[mask]

        # Need minimum data points
        valid_mask = ~np.isnan(window_abs_bps)
        if valid_mask.sum() < 10:
            thresholds.append(np.nan)
            continue

        valid_abs_bps = window_abs_bps[valid_mask]
        valid_ts = window_ts[valid_mask]

        # Calculate durations (time until next swap, or until current_ts for last)
        durations = np.diff(valid_ts, append=current_ts)

        # Calculate time-weighted percentile
        threshold = weighted_percentile(valid_abs_bps, durations, percentile)
        thresholds.append(threshold)

        if i % 50000 == 0 and i > 0:
            print(f"    Percentile processed {i:,}/{len(block_df):,}...")

    return np.array(thresholds)


def weighted_percentile(values, weights, percentile):
    """
    Calculate weighted percentile.

    Args:
        values: Array of values
        weights: Array of weights (durations)
        percentile: Percentile (0-100)

    Returns:
        Weighted percentile value
    """
    # Sort by values
    sorted_indices = np.argsort(values)
    sorted_values = values[sorted_indices]
    sorted_weights = weights[sorted_indices]

    # Calculate cumulative weight
    cumulative_weight = np.cumsum(sorted_weights)
    total_weight = cumulative_weight[-1]

    # Find where cumulative weight reaches percentile
    target_weight = total_weight * (percentile / 100.0)
    idx = np.searchsorted(cumulative_weight, target_weight)

    # Clamp index
    idx = min(idx, len(sorted_values) - 1)

    return sorted_values[idx]


def analyze_signal_periods(block_df, block_lookup, unique_blocks):
    """
    Analyze inside and outside signal periods with execution prices.

    For inside periods:
    - entry_exec_bps: execution bps at block after entry signal
    - max_signal_bps: max |bps_diff| during period
    - max_exec_bps: execution bps at block after max signal
    - capture_rate: entry_exec_bps / max_exec_bps

    For outside periods:
    - max_bps_diff: maximum |bps_diff| during period (missed opportunity)

    Args:
        block_df: DataFrame indexed by block_number with columns:
            - abs_bps_diff, bps_diff, threshold, ratio, timestamp
        block_lookup: Dict mapping block_number to row data
        unique_blocks: Sorted list of block numbers

    Returns:
        inside_periods: List of dicts for inside signal periods
        outside_periods: List of dicts for outside signal periods
    """
    inside_periods = []
    outside_periods = []

    # Track current state
    current_state = None  # 'inside' or 'outside'
    period_start_idx = None
    period_blocks = []

    block_to_idx = {b: i for i, b in enumerate(unique_blocks)}

    for i, block in enumerate(unique_blocks):
        if block not in block_lookup:
            continue

        row = block_lookup[block]
        abs_bps = row['abs_bps_diff']
        threshold = row['threshold']

        if np.isnan(abs_bps) or np.isnan(threshold):
            continue

        # Determine state
        if abs_bps >= threshold:
            new_state = 'inside'
        else:
            new_state = 'outside'

        # Check for state transition
        if current_state is None:
            current_state = new_state
            period_start_idx = i
            period_blocks = [block]
        elif new_state != current_state:
            # Save previous period
            period_record = _compute_period_record(
                period_blocks, block_lookup, unique_blocks, block_to_idx, current_state
            )
            if period_record is not None:
                if current_state == 'inside':
                    inside_periods.append(period_record)
                else:
                    outside_periods.append(period_record)

            # Start new period
            current_state = new_state
            period_start_idx = i
            period_blocks = [block]
        else:
            period_blocks.append(block)

    # Handle last period
    if period_blocks:
        period_record = _compute_period_record(
            period_blocks, block_lookup, unique_blocks, block_to_idx, current_state
        )
        if period_record is not None:
            if current_state == 'inside':
                inside_periods.append(period_record)
            else:
                outside_periods.append(period_record)

    return inside_periods, outside_periods


def _compute_period_record(period_blocks, block_lookup, unique_blocks, block_to_idx, state):
    """Compute statistics for a signal period."""
    if not period_blocks:
        return None

    entry_block = period_blocks[0]
    exit_block = period_blocks[-1]

    entry_row = block_lookup.get(entry_block)
    if entry_row is None:
        return None

    # Get all bps values in period
    bps_values = []
    block_bps_map = {}
    for block in period_blocks:
        row = block_lookup.get(block)
        if row is not None and not np.isnan(row['abs_bps_diff']):
            bps_values.append(row['abs_bps_diff'])
            block_bps_map[block] = row['abs_bps_diff']

    if not bps_values:
        return None

    # Basic period info
    record = {
        'start_block': entry_block,
        'end_block': exit_block,
        'start_ts': entry_row['timestamp'],
        'end_ts': block_lookup.get(exit_block, {}).get('timestamp', np.nan),
        'num_blocks': len(period_blocks),
        'state': state,
    }

    if state == 'inside':
        # Entry signal and execution
        entry_bps = entry_row['abs_bps_diff']
        entry_idx = block_to_idx.get(entry_block)

        # Get execution price (next block after entry)
        entry_exec_bps = np.nan
        if entry_idx is not None and entry_idx + 1 < len(unique_blocks):
            next_block = unique_blocks[entry_idx + 1]
            next_row = block_lookup.get(next_block)
            if next_row is not None:
                # Calculate bps from entry TWAP
                entry_twap = entry_row.get('twap', np.nan)
                next_ratio = next_row.get('ratio', np.nan)
                if not np.isnan(entry_twap) and not np.isnan(next_ratio):
                    entry_exec_bps = abs(calculate_bps_diff(next_ratio, entry_twap))

        # Find max signal in period
        max_bps = max(bps_values)
        max_block = None
        for block in period_blocks:
            if block_bps_map.get(block) == max_bps:
                max_block = block
                break

        # Get execution price at block after max signal
        max_exec_bps = np.nan
        if max_block is not None:
            max_idx = block_to_idx.get(max_block)
            max_row = block_lookup.get(max_block)
            if max_idx is not None and max_idx + 1 < len(unique_blocks):
                next_block = unique_blocks[max_idx + 1]
                next_row = block_lookup.get(next_block)
                if next_row is not None and max_row is not None:
                    max_twap = max_row.get('twap', np.nan)
                    next_ratio = next_row.get('ratio', np.nan)
                    if not np.isnan(max_twap) and not np.isnan(next_ratio):
                        max_exec_bps = abs(calculate_bps_diff(next_ratio, max_twap))

        # Calculate capture rate
        capture_rate = np.nan
        if not np.isnan(entry_exec_bps) and not np.isnan(max_exec_bps) and max_exec_bps > 0:
            capture_rate = entry_exec_bps / max_exec_bps

        record.update({
            'entry_signal_bps': entry_bps,
            'entry_exec_bps': entry_exec_bps,
            'max_signal_bps': max_bps,
            'max_exec_bps': max_exec_bps,
            'capture_rate': capture_rate,
            'threshold': entry_row['threshold'],
        })

    else:  # outside
        # Find max signal in period and get its execution price
        max_bps = max(bps_values)
        max_block = None
        for block in period_blocks:
            if block_bps_map.get(block) == max_bps:
                max_block = block
                break

        # Get execution price at block after max signal (same as inside period logic)
        max_exec_bps = np.nan
        if max_block is not None:
            max_idx = block_to_idx.get(max_block)
            max_row = block_lookup.get(max_block)
            if max_idx is not None and max_idx + 1 < len(unique_blocks):
                next_block = unique_blocks[max_idx + 1]
                next_row = block_lookup.get(next_block)
                if next_row is not None and max_row is not None:
                    max_twap = max_row.get('twap', np.nan)
                    next_ratio = next_row.get('ratio', np.nan)
                    if not np.isnan(max_twap) and not np.isnan(next_ratio):
                        max_exec_bps = abs(calculate_bps_diff(next_ratio, max_twap))

        record.update({
            'max_signal_bps': max_bps,
            'max_exec_bps': max_exec_bps,  # execution at block N+1 after max signal
            'min_bps_diff': min(bps_values),
            'mean_bps_diff': np.mean(bps_values),
            'threshold': entry_row['threshold'],
        })

    return record


def aggregate_monthly(inside_periods, outside_periods):
    """
    Aggregate inside and outside period statistics by month.

    Returns:
        DataFrame with monthly statistics
    """
    rows = []

    # Combine all periods for monthly grouping
    all_periods = []
    for p in inside_periods:
        p_copy = p.copy()
        p_copy['period_type'] = 'inside'
        all_periods.append(p_copy)
    for p in outside_periods:
        p_copy = p.copy()
        p_copy['period_type'] = 'outside'
        all_periods.append(p_copy)

    if not all_periods:
        return pd.DataFrame()

    df = pd.DataFrame(all_periods)
    df['datetime'] = pd.to_datetime(df['start_ts'], unit='s', utc=True)
    df['year_month'] = df['datetime'].dt.strftime('%Y-%m')

    months = sorted(df['year_month'].unique())

    for month in months:
        month_df = df[df['year_month'] == month]
        inside_df = month_df[month_df['period_type'] == 'inside']
        outside_df = month_df[month_df['period_type'] == 'outside']

        row = {'month': month}

        # Inside period stats
        row['inside_periods'] = len(inside_df)
        if len(inside_df) > 0:
            valid_capture = inside_df['capture_rate'].dropna()
            row['capture_rate_avg'] = valid_capture.mean() if len(valid_capture) > 0 else np.nan
            row['capture_rate_median'] = valid_capture.median() if len(valid_capture) > 0 else np.nan
            row['capture_rate_p10'] = valid_capture.quantile(0.10) if len(valid_capture) > 0 else np.nan
            row['capture_rate_p25'] = valid_capture.quantile(0.25) if len(valid_capture) > 0 else np.nan
            row['capture_rate_p75'] = valid_capture.quantile(0.75) if len(valid_capture) > 0 else np.nan
            row['capture_rate_p90'] = valid_capture.quantile(0.90) if len(valid_capture) > 0 else np.nan

            row['entry_signal_bps_avg'] = inside_df['entry_signal_bps'].mean()
            row['entry_signal_bps_median'] = inside_df['entry_signal_bps'].median()
            row['entry_exec_bps_avg'] = inside_df['entry_exec_bps'].dropna().mean()
            row['entry_exec_bps_median'] = inside_df['entry_exec_bps'].dropna().median()
            row['max_signal_bps_avg'] = inside_df['max_signal_bps'].mean()
            row['max_exec_bps_avg'] = inside_df['max_exec_bps'].dropna().mean()
            row['inside_avg_blocks'] = inside_df['num_blocks'].mean()
        else:
            for col in ['capture_rate_avg', 'capture_rate_median', 'capture_rate_p10',
                       'capture_rate_p25', 'capture_rate_p75', 'capture_rate_p90',
                       'entry_signal_bps_avg', 'entry_signal_bps_median',
                       'entry_exec_bps_avg', 'entry_exec_bps_median',
                       'max_signal_bps_avg', 'max_exec_bps_avg', 'inside_avg_blocks']:
                row[col] = np.nan

        # Outside period stats (missed opportunities)
        # Now using max_exec_bps (execution at block N+1 after max signal)
        row['outside_periods'] = len(outside_df)
        if len(outside_df) > 0:
            # Signal bps (for reference)
            signal_bps = outside_df['max_signal_bps']
            row['missed_signal_bps_avg'] = signal_bps.mean()
            row['missed_signal_bps_median'] = signal_bps.median()

            # Execution bps (at block N+1 after max signal) - the key metric
            exec_bps = outside_df['max_exec_bps'].dropna()
            if len(exec_bps) > 0:
                row['missed_exec_bps_avg'] = exec_bps.mean()
                row['missed_exec_bps_median'] = exec_bps.median()
                row['missed_exec_bps_p10'] = exec_bps.quantile(0.10)
                row['missed_exec_bps_p25'] = exec_bps.quantile(0.25)
                row['missed_exec_bps_p75'] = exec_bps.quantile(0.75)
                row['missed_exec_bps_p90'] = exec_bps.quantile(0.90)
                row['missed_exec_bps_max'] = exec_bps.max()
            else:
                for col in ['missed_exec_bps_avg', 'missed_exec_bps_median',
                           'missed_exec_bps_p10', 'missed_exec_bps_p25',
                           'missed_exec_bps_p75', 'missed_exec_bps_p90', 'missed_exec_bps_max']:
                    row[col] = np.nan

            row['outside_avg_blocks'] = outside_df['num_blocks'].mean()
        else:
            for col in ['missed_signal_bps_avg', 'missed_signal_bps_median',
                       'missed_exec_bps_avg', 'missed_exec_bps_median',
                       'missed_exec_bps_p10', 'missed_exec_bps_p25',
                       'missed_exec_bps_p75', 'missed_exec_bps_p90', 'missed_exec_bps_max',
                       'outside_avg_blocks']:
                row[col] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


def run_analysis(block_df, unique_blocks, window_days, percentile, output_dir, df_original):
    """
    Run capture/missed analysis for a specific window and percentile.

    Key methodology:
    - TWAP: Time-weighted average of ratio over window (same as before)
    - Percentile threshold: TIME-WEIGHTED percentile of |bps_diff|
      Each block's |bps_diff| is weighted by duration until next swap.
    - Warm-up: Only at start of data (need enough time for rolling window)
    - Monthly aggregation: Periods assigned to month by start_ts

    Args:
        block_df: DataFrame with block-level data (unused, for API compat)
        unique_blocks: Sorted list of block numbers
        window_days: Window in days for both TWAP and percentile
        percentile: Percentile for threshold (e.g., 95 or 98)
        output_dir: Output directory
        df_original: Original block_df for calculations

    Returns:
        Monthly aggregated DataFrame
    """
    print(f"\n{'='*60}")
    print(f"Analyzing: {window_days}d window, p{percentile} threshold")
    print(f"{'='*60}")

    # Calculate TWAP for this specific window
    window_seconds = window_days * 24 * 60 * 60
    block_df = df_original.reset_index()  # Reset index to get block_number as column

    print(f"  Calculating {window_days}d TWAP...")
    block_df['twap'] = calculate_rolling_twap(block_df, window_seconds)
    block_df['bps_diff'] = block_df.apply(
        lambda r: calculate_bps_diff(r['ratio'], r['twap']), axis=1
    )
    block_df['abs_bps_diff'] = block_df['bps_diff'].abs()

    # Calculate TIME-WEIGHTED rolling percentile threshold
    # (do this before setting index, as we need timestamp column)
    print(f"  Calculating p{percentile} time-weighted threshold of |bps_diff|...")
    thresholds = calculate_rolling_percentile_threshold(block_df, window_seconds, percentile)
    block_df['threshold'] = thresholds

    # Set block_number as index
    block_df = block_df.set_index('block_number')

    # Filter to valid rows
    valid_mask = ~block_df['threshold'].isna() & ~block_df['abs_bps_diff'].isna()
    valid_df = block_df[valid_mask].copy()
    print(f"  Valid blocks with threshold: {len(valid_df):,}")

    if len(valid_df) == 0:
        print("  No valid data for analysis")
        return pd.DataFrame()

    # Create block lookup
    block_lookup = {}
    for block in unique_blocks:
        if block in valid_df.index:
            row = valid_df.loc[block]
            block_lookup[block] = {
                'abs_bps_diff': row['abs_bps_diff'],
                'bps_diff': row['bps_diff'],
                'threshold': row['threshold'],
                'ratio': row['ratio'],
                'twap': row['twap'],
                'timestamp': row['timestamp'],
            }

    # Analyze signal periods
    print(f"  Analyzing signal periods...")
    inside_periods, outside_periods = analyze_signal_periods(
        valid_df, block_lookup, unique_blocks
    )

    print(f"  Found {len(inside_periods):,} inside periods, {len(outside_periods):,} outside periods")

    # Aggregate by month
    monthly_df = aggregate_monthly(inside_periods, outside_periods)

    # Save output
    output_file = os.path.join(output_dir, f"capture_missed_block_last_{window_days}d_p{percentile}.csv")
    monthly_df.to_csv(output_file, index=False)
    print(f"  Saved: {output_file}")

    # Also save raw period data for debugging
    if inside_periods:
        inside_file = os.path.join(output_dir, f"raw_inside_block_last_{window_days}d_p{percentile}.csv")
        pd.DataFrame(inside_periods).to_csv(inside_file, index=False)
        print(f"  Saved raw inside periods: {inside_file}")

    if outside_periods:
        outside_file = os.path.join(output_dir, f"raw_outside_block_last_{window_days}d_p{percentile}.csv")
        pd.DataFrame(outside_periods).to_csv(outside_file, index=False)
        print(f"  Saved raw outside periods: {outside_file}")

    return monthly_df


def main():
    parser = argparse.ArgumentParser(description="Analyze capture and missed opportunities")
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

    # Configuration
    windows = [7, 14, 30]
    percentiles = [95, 98]

    print("=" * 60)
    print("Capture & Missed Opportunity Analysis")
    print("=" * 60)
    print(f"TWAP windows: {windows} days")
    print(f"Percentiles: {percentiles}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    lido_df = load_lido_prices(args.lido)

    print(f"\nLoading swap data from {args.swaps}...")
    df = pd.read_csv(args.swaps)
    print(f"  Loaded {len(df):,} swaps")

    # Process data
    df['block_number'] = df['transaction'].apply(extract_block_number)
    df['mid_price'] = df['sqrtPriceX96'].apply(sqrt_price_x96_to_price)
    df['lido_price'] = get_lido_price_at_swap(df['timestamp'].values, lido_df)
    df['ratio'] = df['mid_price'] / df['lido_price']

    # Filter invalid
    df = df[(df['ratio'] > 0) & (df['ratio'] < 10) & df['block_number'].notna()].copy()
    df = df.sort_values(['timestamp', 'logIndex']).reset_index(drop=True)
    print(f"  Valid swaps: {len(df):,}")

    # Get last swap per block
    print(f"\nUsing last swap per block...")
    last_swap_idx = df.groupby('block_number')['logIndex'].idxmax()
    block_df = df.loc[last_swap_idx].copy()
    print(f"  Blocks with swaps: {len(block_df):,}")

    unique_blocks = sorted(block_df['block_number'].unique())

    # Set block_number as index for easy lookup
    block_df = block_df.set_index('block_number')

    # Run analysis for each combination (TWAP calculated per window)
    results = {}
    for window in windows:
        for pct in percentiles:
            key = f"{window}d_p{pct}"
            results[key] = run_analysis(None, unique_blocks, window, pct, args.output_dir, block_df.copy())

    print(f"\n{'='*60}")
    print("Analysis Complete!")
    print(f"{'='*60}")
    print(f"Generated {len(results)} output files")

    # Print summary
    for key, df in results.items():
        if len(df) > 0:
            print(f"\n{key}:")
            print(f"  Months: {len(df)}")
            print(f"  Avg capture rate: {df['capture_rate_avg'].mean():.1%}")
            print(f"  Avg missed exec bps: {df['missed_exec_bps_avg'].mean():.1f}")


if __name__ == "__main__":
    main()
