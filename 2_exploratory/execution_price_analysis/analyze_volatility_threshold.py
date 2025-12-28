#!/usr/bin/env python3
"""
Analyze the relationship between historical volatility and optimal signal thresholds.

Goal: Determine how to set thresholds dynamically based on recent volatility
to capture high deviations while maintaining a target trade frequency.

This script:
1. Calculates rolling volatility (std of bps_diff) over various windows
2. Records daily/weekly max |bps_diff| (the "opportunity ceiling")
3. Analyzes relationship: volatility → expected max deviation
4. Backtests threshold strategies: fixed vs volatility-adjusted
5. Reports trade frequency and capture efficiency at various thresholds

Key metrics:
- rolling_std: Std of bps_diff over past N days (volatility proxy)
- daily_max: Max |bps_diff| each day (opportunity ceiling)
- capture_rate: What % of max deviation you capture at threshold T
- trade_frequency: Trades per month at threshold T

Usage:
    python analyze_volatility_threshold.py
"""

import argparse
import os
import re
from decimal import Decimal
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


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
    """Calculate rolling TWAP for all rows efficiently."""
    print(f"  Calculating TWAP with {window_seconds // 86400}d window...")

    twaps = []
    timestamps = df['timestamp'].values
    ratios = df['ratio'].values

    for i in range(len(df)):
        current_ts = timestamps[i]
        window_start = current_ts - window_seconds

        # Get data in window
        mask = (timestamps >= window_start) & (timestamps < current_ts)
        window_ratios = ratios[mask]
        window_ts = timestamps[mask]

        if len(window_ratios) < 10:
            twaps.append(np.nan)
            continue

        # Calculate durations
        durations = np.diff(window_ts, append=current_ts)

        # Filter outliers (1st/99th percentile)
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


def analyze_volatility_relationship(df, output_dir):
    """
    Analyze the relationship between volatility and max deviation.

    For each day:
    - Calculate rolling volatility (std of bps_diff over past N days)
    - Record max |bps_diff| that day
    - Build relationship: volatility → expected max
    """
    print("\n" + "="*60)
    print("Analyzing Volatility → Max Deviation Relationship")
    print("="*60)

    # Use last swap per block
    last_swap_idx = df.groupby('block_number')['logIndex'].idxmax()
    block_df = df.loc[last_swap_idx].copy()
    print(f"Using last swap per block: {len(block_df):,} blocks")

    # Add date column
    block_df['date'] = pd.to_datetime(block_df['timestamp'], unit='s', utc=True).dt.date

    # Calculate daily statistics
    daily_stats = block_df.groupby('date').agg({
        'bps_diff': ['mean', 'std', 'min', 'max', 'count'],
        'timestamp': 'max'
    }).reset_index()
    daily_stats.columns = ['date', 'bps_mean', 'bps_std', 'bps_min', 'bps_max', 'swap_count', 'last_ts']
    daily_stats['bps_abs_max'] = daily_stats.apply(
        lambda r: max(abs(r['bps_min']), abs(r['bps_max'])), axis=1
    )

    print(f"Days with data: {len(daily_stats)}")

    # Calculate rolling volatility (std of bps_diff over past N days)
    for window in [7, 14, 30]:
        col_name = f'rolling_std_{window}d'
        daily_stats[col_name] = daily_stats['bps_std'].rolling(window=window, min_periods=3).mean()

    # Calculate rolling max (what was the max in prior N days)
    for window in [7, 14, 30]:
        col_name = f'rolling_max_{window}d'
        daily_stats[col_name] = daily_stats['bps_abs_max'].rolling(window=window, min_periods=3).max()

    # Analyze relationship: volatility → next day's max
    print("\n--- Volatility → Max Deviation Relationship ---")

    # Shift to predict next day's max from today's volatility
    daily_stats['next_day_max'] = daily_stats['bps_abs_max'].shift(-1)

    # Bucket by volatility and see expected max
    for window in [7, 14, 30]:
        vol_col = f'rolling_std_{window}d'
        valid = daily_stats[[vol_col, 'next_day_max']].dropna()

        if len(valid) < 10:
            continue

        # Create volatility buckets
        valid['vol_bucket'] = pd.qcut(valid[vol_col], q=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])

        print(f"\n{window}d Rolling Volatility → Next Day Max:")
        bucket_stats = valid.groupby('vol_bucket')['next_day_max'].agg(['mean', 'median', 'std', 'count'])
        print(bucket_stats.to_string())

    # Save daily stats
    output_file = os.path.join(output_dir, "daily_volatility_stats.csv")
    daily_stats.to_csv(output_file, index=False)
    print(f"\nSaved daily stats to: {output_file}")

    return daily_stats


def analyze_threshold_strategies(df, daily_stats, output_dir):
    """
    Backtest various threshold strategies.

    Strategies:
    1. Fixed threshold: Always use X bps
    2. Volatility-adjusted: threshold = k × rolling_std
    3. Percentile-based: threshold = Nth percentile of recent |bps_diff|
    """
    print("\n" + "="*60)
    print("Backtesting Threshold Strategies")
    print("="*60)

    # Use last swap per block
    last_swap_idx = df.groupby('block_number')['logIndex'].idxmax()
    block_df = df.loc[last_swap_idx].copy()
    block_df['date'] = pd.to_datetime(block_df['timestamp'], unit='s', utc=True).dt.date
    block_df['year_month'] = pd.to_datetime(block_df['timestamp'], unit='s', utc=True).dt.strftime('%Y-%m')

    # Merge with daily stats to get volatility at each block
    block_df = block_df.merge(
        daily_stats[['date', 'rolling_std_7d', 'rolling_std_14d', 'rolling_std_30d']],
        on='date', how='left'
    )

    results = []

    # Strategy 1: Fixed thresholds
    print("\n--- Strategy 1: Fixed Thresholds ---")
    for threshold in [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]:
        signals = block_df[abs(block_df['bps_diff']) >= threshold]

        if len(signals) == 0:
            continue

        monthly_counts = signals.groupby('year_month').size()
        avg_per_month = monthly_counts.mean()

        # Calculate capture efficiency: avg signal / avg daily max
        avg_signal = abs(signals['bps_diff']).mean()
        daily_max_on_signal_days = block_df[block_df['date'].isin(signals['date'].unique())].groupby('date')['bps_diff'].apply(lambda x: max(abs(x.min()), abs(x.max()))).mean()
        capture_rate = avg_signal / daily_max_on_signal_days if daily_max_on_signal_days > 0 else 0

        results.append({
            'strategy': 'Fixed',
            'param': f'{threshold}bps',
            'total_signals': len(signals),
            'avg_per_month': avg_per_month,
            'avg_signal_bps': avg_signal,
            'capture_rate': capture_rate
        })

        print(f"  {threshold}bps: {len(signals):,} signals, {avg_per_month:.1f}/month, avg={avg_signal:.1f}bps, capture={capture_rate:.1%}")

    # Strategy 2: Volatility-adjusted (threshold = k × rolling_std)
    print("\n--- Strategy 2: Volatility-Adjusted (k × rolling_std_14d) ---")
    for k in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        valid_blocks = block_df[block_df['rolling_std_14d'].notna()].copy()
        valid_blocks['dynamic_threshold'] = k * valid_blocks['rolling_std_14d']
        signals = valid_blocks[abs(valid_blocks['bps_diff']) >= valid_blocks['dynamic_threshold']]

        if len(signals) == 0:
            continue

        monthly_counts = signals.groupby('year_month').size()
        avg_per_month = monthly_counts.mean()
        avg_signal = abs(signals['bps_diff']).mean()
        avg_threshold = signals['dynamic_threshold'].mean()

        results.append({
            'strategy': 'Vol-Adjusted',
            'param': f'{k}×std',
            'total_signals': len(signals),
            'avg_per_month': avg_per_month,
            'avg_signal_bps': avg_signal,
            'avg_threshold': avg_threshold
        })

        print(f"  {k}×std: {len(signals):,} signals, {avg_per_month:.1f}/month, avg_signal={avg_signal:.1f}bps, avg_threshold={avg_threshold:.1f}bps")

    # Strategy 3: Percentile-based (threshold = Nth percentile of recent |bps_diff|)
    print("\n--- Strategy 3: Percentile-Based (Nth percentile of 14d |bps_diff|) ---")

    # Calculate rolling percentiles
    block_df['abs_bps'] = abs(block_df['bps_diff'])

    for pct in [90, 92, 94, 96, 98]:
        # Calculate rolling percentile threshold
        block_df[f'pct_{pct}_14d'] = block_df['abs_bps'].rolling(window=1000, min_periods=100).quantile(pct/100)

        valid_blocks = block_df[block_df[f'pct_{pct}_14d'].notna()].copy()
        signals = valid_blocks[valid_blocks['abs_bps'] >= valid_blocks[f'pct_{pct}_14d']]

        if len(signals) == 0:
            continue

        monthly_counts = signals.groupby('year_month').size()
        avg_per_month = monthly_counts.mean()
        avg_signal = signals['abs_bps'].mean()
        avg_threshold = signals[f'pct_{pct}_14d'].mean()

        results.append({
            'strategy': 'Percentile',
            'param': f'p{pct}',
            'total_signals': len(signals),
            'avg_per_month': avg_per_month,
            'avg_signal_bps': avg_signal,
            'avg_threshold': avg_threshold
        })

        print(f"  p{pct}: {len(signals):,} signals, {avg_per_month:.1f}/month, avg_signal={avg_signal:.1f}bps, avg_threshold={avg_threshold:.1f}bps")

    # Save results
    results_df = pd.DataFrame(results)
    output_file = os.path.join(output_dir, "threshold_strategy_comparison.csv")
    results_df.to_csv(output_file, index=False)
    print(f"\nSaved strategy comparison to: {output_file}")

    return results_df


def analyze_monthly_volatility(df, output_dir):
    """
    Analyze volatility and max deviation by month.
    Shows how volatile each month was and what thresholds would have been appropriate.
    """
    print("\n" + "="*60)
    print("Monthly Volatility Analysis")
    print("="*60)

    # Use last swap per block
    last_swap_idx = df.groupby('block_number')['logIndex'].idxmax()
    block_df = df.loc[last_swap_idx].copy()
    block_df['year_month'] = pd.to_datetime(block_df['timestamp'], unit='s', utc=True).dt.strftime('%Y-%m')
    block_df['abs_bps'] = abs(block_df['bps_diff'])

    # Monthly stats
    monthly = block_df.groupby('year_month').agg({
        'bps_diff': ['mean', 'std'],
        'abs_bps': ['mean', 'max', lambda x: np.percentile(x, 90), lambda x: np.percentile(x, 95)],
        'block_number': 'count'
    }).reset_index()
    monthly.columns = ['month', 'bps_mean', 'bps_std', 'abs_bps_mean', 'abs_bps_max', 'abs_bps_p90', 'abs_bps_p95', 'block_count']

    # Calculate recommended thresholds for ~3-5 trades per month
    monthly['threshold_for_5_trades'] = monthly.apply(
        lambda r: block_df[block_df['year_month'] == r['month']]['abs_bps'].nlargest(5).min()
        if r['block_count'] >= 5 else np.nan, axis=1
    )
    monthly['threshold_for_3_trades'] = monthly.apply(
        lambda r: block_df[block_df['year_month'] == r['month']]['abs_bps'].nlargest(3).min()
        if r['block_count'] >= 3 else np.nan, axis=1
    )

    print("\nMonthly Stats (bps):")
    print(monthly.to_string())

    # Save
    output_file = os.path.join(output_dir, "monthly_volatility_analysis.csv")
    monthly.to_csv(output_file, index=False)
    print(f"\nSaved monthly analysis to: {output_file}")

    # Summary
    print("\n--- Summary ---")
    print(f"Average monthly volatility (std): {monthly['bps_std'].mean():.2f} bps")
    print(f"Average monthly max: {monthly['abs_bps_max'].mean():.2f} bps")
    print(f"Average p95: {monthly['abs_bps_p95'].mean():.2f} bps")
    print(f"Average threshold for 5 trades/month: {monthly['threshold_for_5_trades'].mean():.2f} bps")
    print(f"Average threshold for 3 trades/month: {monthly['threshold_for_3_trades'].mean():.2f} bps")

    return monthly


def main():
    parser = argparse.ArgumentParser(description="Analyze volatility vs threshold relationship")
    parser.add_argument("--swaps", type=str,
                        default="data/mainnet/wsteth_eth_swaps_sorted.csv",
                        help="Input CSV file with raw Uniswap swap data")
    parser.add_argument("--lido", type=str,
                        default="data/lido/lido_transfers_sorted.csv",
                        help="Input CSV file with Lido transfers data")
    parser.add_argument("--output-dir", type=str,
                        default="2_exploratory/execution_price_analysis",
                        help="Output directory for results")
    parser.add_argument("--twap-window", type=int, default=14,
                        help="TWAP window in days (default: 14)")
    args = parser.parse_args()

    print("=" * 60)
    print("Volatility vs Threshold Analysis")
    print("=" * 60)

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

    # Calculate TWAP and bps_diff
    window_seconds = args.twap_window * 24 * 60 * 60
    df['twap'] = calculate_rolling_twap(df, window_seconds)
    df['bps_diff'] = df.apply(lambda r: calculate_bps_diff(r['ratio'], r['twap']), axis=1)

    # Filter to valid bps_diff
    df = df[df['bps_diff'].notna()].copy()
    print(f"  Swaps with valid TWAP: {len(df):,}")

    # Run analyses
    daily_stats = analyze_volatility_relationship(df, args.output_dir)
    monthly_stats = analyze_monthly_volatility(df, args.output_dir)
    strategy_results = analyze_threshold_strategies(df, daily_stats, args.output_dir)

    print("\n" + "="*60)
    print("Analysis Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
