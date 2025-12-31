#!/usr/bin/env python3
"""
Lido Price Change Analysis.

Analyzes the frequency and magnitude of Lido stETH/ETH price changes.
Lido price = totalPooledEther / totalShares

Outputs:
- Time between price changes (seconds, minutes, hours)
- BPS change per price update
- Percentile statistics: min/1/10/25/50/75/90/99/max
"""

import os
import numpy as np
import pandas as pd

# Constants
LIDO_FILE = "data/lido/lido_transfers_sorted.csv"
OUTPUT_DIR = "2_exploratory/lido_price_analysis/output"


def load_lido_data():
    """Load and prepare Lido price data."""
    print(f"Loading Lido data from {LIDO_FILE}...")
    df = pd.read_csv(LIDO_FILE)

    # Convert to numeric
    df['totalPooledEther'] = pd.to_numeric(df['totalPooledEther'], errors='coerce')
    df['totalShares'] = pd.to_numeric(df['totalShares'], errors='coerce')
    df['blockTime'] = pd.to_numeric(df['blockTime'], errors='coerce')
    df['block'] = pd.to_numeric(df['block'], errors='coerce')

    # Calculate Lido price
    df['lido_price'] = df['totalPooledEther'] / df['totalShares']

    # Filter valid data
    df = df[df['lido_price'].notna() & (df['lido_price'] > 0)].copy()
    df = df.sort_values('blockTime').reset_index(drop=True)

    # Add datetime
    df['datetime'] = pd.to_datetime(df['blockTime'], unit='s', utc=True)

    print(f"  Loaded {len(df):,} Lido price points")
    print(f"  Date range: {df['datetime'].min()} to {df['datetime'].max()}")

    return df


def analyze_price_changes(df):
    """Analyze time between changes and BPS magnitude of changes."""
    print("\nAnalyzing price changes...")

    # Get unique prices (deduplicate consecutive same prices)
    df['price_changed'] = df['lido_price'] != df['lido_price'].shift(1)
    price_changes = df[df['price_changed']].copy()

    print(f"  Total records: {len(df):,}")
    print(f"  Unique price changes: {len(price_changes):,}")

    # Calculate time between changes (in seconds)
    price_changes['time_since_last'] = price_changes['blockTime'].diff()

    # Calculate BPS change from previous price
    price_changes['prev_price'] = price_changes['lido_price'].shift(1)
    price_changes['bps_change'] = (
        (price_changes['lido_price'] - price_changes['prev_price'])
        / price_changes['prev_price'] * 10000
    )

    # Drop first row (no previous price)
    price_changes = price_changes.dropna(subset=['time_since_last', 'bps_change'])

    return price_changes


def calculate_percentiles(series, name):
    """Calculate percentile statistics for a series."""
    percentiles = [0, 1, 10, 25, 50, 75, 90, 99, 100]
    values = np.percentile(series.dropna(), percentiles)

    stats = {
        'metric': name,
        'count': len(series.dropna()),
        'mean': series.mean(),
        'std': series.std(),
    }

    for p, v in zip(percentiles, values):
        if p == 0:
            stats['min'] = v
        elif p == 100:
            stats['max'] = v
        else:
            stats[f'p{p}'] = v

    return stats


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("Lido Price Change Analysis")
    print("=" * 70)

    # Load data
    df = load_lido_data()

    # Analyze price changes
    price_changes = analyze_price_changes(df)

    # Calculate statistics
    print("\n" + "=" * 70)
    print("PERCENTILE STATISTICS")
    print("=" * 70)

    stats_list = []

    # Time between changes (seconds)
    time_stats = calculate_percentiles(price_changes['time_since_last'], 'time_between_changes_seconds')
    stats_list.append(time_stats)

    # Time between changes (minutes)
    time_min_stats = calculate_percentiles(price_changes['time_since_last'] / 60, 'time_between_changes_minutes')
    stats_list.append(time_min_stats)

    # Time between changes (hours)
    time_hr_stats = calculate_percentiles(price_changes['time_since_last'] / 3600, 'time_between_changes_hours')
    stats_list.append(time_hr_stats)

    # BPS change (absolute)
    bps_abs_stats = calculate_percentiles(price_changes['bps_change'].abs(), 'bps_change_absolute')
    stats_list.append(bps_abs_stats)

    # BPS change (signed - to see direction)
    bps_signed_stats = calculate_percentiles(price_changes['bps_change'], 'bps_change_signed')
    stats_list.append(bps_signed_stats)

    # Create stats dataframe
    stats_df = pd.DataFrame(stats_list)

    # Reorder columns
    col_order = ['metric', 'count', 'mean', 'std', 'min', 'p1', 'p10', 'p25', 'p50', 'p75', 'p90', 'p99', 'max']
    stats_df = stats_df[col_order]

    # Print results
    print("\nTime Between Price Changes:")
    print("-" * 70)
    time_row = stats_df[stats_df['metric'] == 'time_between_changes_minutes'].iloc[0]
    print(f"  Count: {int(time_row['count']):,} price changes")
    print(f"  Mean:  {time_row['mean']:.2f} minutes ({time_row['mean']/60:.2f} hours)")
    print(f"  Std:   {time_row['std']:.2f} minutes")
    print()
    print(f"  Percentiles (minutes):")
    print(f"    Min:  {time_row['min']:.4f}")
    print(f"    P1:   {time_row['p1']:.4f}")
    print(f"    P10:  {time_row['p10']:.4f}")
    print(f"    P25:  {time_row['p25']:.4f}")
    print(f"    P50:  {time_row['p50']:.4f} (median)")
    print(f"    P75:  {time_row['p75']:.4f}")
    print(f"    P90:  {time_row['p90']:.4f}")
    print(f"    P99:  {time_row['p99']:.4f}")
    print(f"    Max:  {time_row['max']:.2f}")

    print("\nBPS Change Per Update (Absolute):")
    print("-" * 70)
    bps_row = stats_df[stats_df['metric'] == 'bps_change_absolute'].iloc[0]
    print(f"  Count: {int(bps_row['count']):,} price changes")
    print(f"  Mean:  {bps_row['mean']:.6f} bps")
    print(f"  Std:   {bps_row['std']:.6f} bps")
    print()
    print(f"  Percentiles (bps):")
    print(f"    Min:  {bps_row['min']:.8f}")
    print(f"    P1:   {bps_row['p1']:.8f}")
    print(f"    P10:  {bps_row['p10']:.8f}")
    print(f"    P25:  {bps_row['p25']:.8f}")
    print(f"    P50:  {bps_row['p50']:.8f} (median)")
    print(f"    P75:  {bps_row['p75']:.8f}")
    print(f"    P90:  {bps_row['p90']:.8f}")
    print(f"    P99:  {bps_row['p99']:.6f}")
    print(f"    Max:  {bps_row['max']:.4f}")

    print("\nBPS Change Per Update (Signed - shows direction):")
    print("-" * 70)
    bps_signed_row = stats_df[stats_df['metric'] == 'bps_change_signed'].iloc[0]
    positive_pct = (price_changes['bps_change'] > 0).mean() * 100
    negative_pct = (price_changes['bps_change'] < 0).mean() * 100
    zero_pct = (price_changes['bps_change'] == 0).mean() * 100
    print(f"  Positive changes: {positive_pct:.2f}%")
    print(f"  Negative changes: {negative_pct:.2f}%")
    print(f"  Zero changes:     {zero_pct:.2f}%")
    print()
    print(f"  Percentiles (bps):")
    print(f"    Min:  {bps_signed_row['min']:.6f}")
    print(f"    P1:   {bps_signed_row['p1']:.6f}")
    print(f"    P10:  {bps_signed_row['p10']:.8f}")
    print(f"    P25:  {bps_signed_row['p25']:.8f}")
    print(f"    P50:  {bps_signed_row['p50']:.8f} (median)")
    print(f"    P75:  {bps_signed_row['p75']:.8f}")
    print(f"    P90:  {bps_signed_row['p90']:.8f}")
    print(f"    P99:  {bps_signed_row['p99']:.6f}")
    print(f"    Max:  {bps_signed_row['max']:.4f}")

    # Save results
    stats_file = os.path.join(OUTPUT_DIR, "lido_price_change_percentiles.csv")
    stats_df.to_csv(stats_file, index=False)
    print(f"\nSaved: {stats_file}")

    # Save raw price changes for further analysis
    changes_file = os.path.join(OUTPUT_DIR, "lido_price_changes.csv")
    price_changes[['block', 'blockTime', 'datetime', 'lido_price',
                   'prev_price', 'bps_change', 'time_since_last']].to_csv(changes_file, index=False)
    print(f"Saved: {changes_file}")

    # Additional analysis: changes by year
    print("\n" + "=" * 70)
    print("ANNUAL BREAKDOWN")
    print("=" * 70)

    price_changes['year'] = price_changes['datetime'].dt.year
    annual_stats = price_changes.groupby('year').agg({
        'bps_change': ['count', 'mean', 'std', lambda x: x.abs().mean()],
        'time_since_last': ['mean', 'median']
    }).round(6)
    annual_stats.columns = ['n_changes', 'mean_bps', 'std_bps', 'mean_abs_bps',
                            'mean_time_sec', 'median_time_sec']
    annual_stats['mean_time_min'] = annual_stats['mean_time_sec'] / 60
    annual_stats['median_time_min'] = annual_stats['median_time_sec'] / 60

    print("\n" + annual_stats.to_string())

    annual_file = os.path.join(OUTPUT_DIR, "lido_price_changes_annual.csv")
    annual_stats.to_csv(annual_file)
    print(f"\nSaved: {annual_file}")

    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)


if __name__ == "__main__":
    main()
