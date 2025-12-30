#!/usr/bin/env python3
"""
Analyze monthly ratio percentiles relative to 2-year distribution.

For each month from 2024-01 to 2025-12:
1. Get all block-last ratios (uniswap_price / lido_price)
2. Forward-fill ratio for blocks without swaps (using prior block's ratio)
3. Calculate min/10/25/50/75/90/max percentiles of that month's ratios
4. Calculate where each monthly percentile falls in the full 2-year distribution

Output shows how each month's ratio distribution compares to the full period.
"""

import os
import re
from decimal import Decimal
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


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


def main():
    # Paths
    swaps_file = "data/mainnet/wsteth_eth_swaps_sorted.csv"
    lido_file = "data/lido/lido_transfers_sorted.csv"
    output_dir = "2_exploratory/monthly_ratio_percentiles"

    print("=" * 70)
    print("Monthly Ratio Percentile Analysis (with forward-fill)")
    print("=" * 70)

    # Load Lido prices
    lido_df = load_lido_prices(lido_file)

    # Load swap data
    print(f"\nLoading swap data from {swaps_file}...")
    df = pd.read_csv(swaps_file)
    print(f"  Loaded {len(df):,} swaps")

    # Extract block numbers
    print("Extracting block numbers...")
    df['block_number'] = df['transaction'].apply(extract_block_number)

    # Calculate mid price
    print("Calculating mid price from sqrtPriceX96...")
    df['mid_price'] = df['sqrtPriceX96'].apply(sqrt_price_x96_to_price)

    # Get Lido price at each swap
    print("Getting Lido price at each swap time...")
    df['lido_price'] = get_lido_price_at_swap(df['timestamp'].values, lido_df)

    # Calculate ratio
    df['ratio'] = df['mid_price'] / df['lido_price']

    # Filter valid data
    df = df[(df['ratio'] > 0.9) & (df['ratio'] < 1.1) & df['block_number'].notna()].copy()
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s', utc=True)
    df = df.sort_values(['timestamp', 'logIndex']).reset_index(drop=True)
    print(f"  Valid swaps: {len(df):,}")

    # Get last swap per block
    print("\nAggregating to block-last prices...")
    last_swap_idx = df.groupby('block_number')['logIndex'].idxmax()
    block_df = df.loc[last_swap_idx][['block_number', 'timestamp', 'ratio', 'datetime']].copy()
    block_df = block_df.sort_values('block_number').reset_index(drop=True)
    print(f"  Blocks with swaps: {len(block_df):,}")

    # Filter to 2024-01 onwards
    block_df = block_df[block_df['datetime'] >= '2024-01-01'].copy()

    # Get block range
    min_block = int(block_df['block_number'].min())
    max_block = int(block_df['block_number'].max())
    print(f"  Block range: {min_block:,} to {max_block:,}")

    # Create full block sequence and forward-fill
    print("\nCreating full block sequence with forward-fill...")
    all_blocks = pd.DataFrame({'block_number': range(min_block, max_block + 1)})
    all_blocks = all_blocks.merge(
        block_df[['block_number', 'ratio', 'timestamp']],
        on='block_number',
        how='left'
    )

    # Forward-fill ratio
    all_blocks['ratio'] = all_blocks['ratio'].ffill()

    # Forward-fill timestamp (for month assignment)
    all_blocks['timestamp'] = all_blocks['timestamp'].ffill()
    all_blocks['datetime'] = pd.to_datetime(all_blocks['timestamp'], unit='s', utc=True)
    all_blocks['month'] = all_blocks['datetime'].dt.strftime('%Y-%m')

    # Drop any remaining NaN (first few blocks before any swap)
    all_blocks = all_blocks.dropna(subset=['ratio'])

    print(f"  Total blocks after forward-fill: {len(all_blocks):,}")
    print(f"  Coverage: {len(all_blocks) / (max_block - min_block + 1) * 100:.1f}%")

    # Get all ratios for 2-year percentile calculation
    all_ratios = all_blocks['ratio'].values
    print(f"\nTotal ratios for 2-year distribution: {len(all_ratios):,}")
    print(f"  Min: {np.min(all_ratios):.6f}")
    print(f"  Max: {np.max(all_ratios):.6f}")
    print(f"  Mean: {np.mean(all_ratios):.6f}")

    # Calculate monthly percentiles first (needed for chart)
    print("\nCalculating monthly percentiles...")
    chart_percentiles = [1, 10, 25, 50, 75, 90, 99]
    months = sorted(all_blocks['month'].unique())

    # Store monthly percentile data with start/end dates for stepped lines
    monthly_pct_data = []
    for month in months:
        month_df = all_blocks[all_blocks['month'] == month]
        month_ratios = month_df['ratio'].values
        # Get start and end dates of the month
        start_date = pd.to_datetime(month_df['timestamp'].min(), unit='s', utc=True)
        end_date = pd.to_datetime(month_df['timestamp'].max(), unit='s', utc=True)

        row = {'month': month, 'start_date': start_date, 'end_date': end_date}
        for p in chart_percentiles:
            row[f'p{p}'] = np.percentile(month_ratios, p)
        monthly_pct_data.append(row)

    monthly_pct_df = pd.DataFrame(monthly_pct_data)

    # Create line chart
    print("\nCreating ratio time series chart with monthly percentiles...")

    # Calculate 2-year percentiles for horizontal lines
    two_year_pct_values = {p: np.percentile(all_ratios, p) for p in chart_percentiles}

    # Y-axis limits from 0.1 and 99.9 percentile to filter outliers
    y_min = np.percentile(all_ratios, 0.1)
    y_max = np.percentile(all_ratios, 99.9)

    # Downsample for plotting (every 100th block to keep chart manageable)
    plot_df = all_blocks.iloc[::100].copy()

    fig, ax = plt.subplots(figsize=(16, 8))

    # Plot the actual ratio as a continuous line first (so it's behind percentile lines)
    ax.plot(plot_df['datetime'], plot_df['ratio'],
            linewidth=0.5, color='#2196F3', alpha=0.7, label='Ratio', zorder=1)

    # Add 2-year percentile horizontal lines (black, with thick median)
    linestyles_2yr = {
        1: '--',
        10: '-.',
        25: ':',
        50: '-',
        75: ':',
        90: '-.',
        99: '--',
    }

    for p, val in two_year_pct_values.items():
        linewidth = 3.0 if p == 50 else 1.0
        alpha = 1.0 if p == 50 else 0.6
        ax.axhline(y=val, color='black', linestyle=linestyles_2yr[p],
                   linewidth=linewidth, alpha=alpha, label=f'2yr P{p}: {val:.6f}', zorder=2)

    # Colors for monthly percentile lines
    monthly_colors = {
        1: '#d32f2f',    # red (extreme low)
        10: '#f57c00',   # orange
        25: '#fbc02d',   # yellow
        50: '#4caf50',   # green (median)
        75: '#00bcd4',   # cyan
        90: '#9c27b0',   # purple
        99: '#e91e63',   # pink (extreme high)
    }

    # Plot monthly percentiles as stepped horizontal lines
    for p in chart_percentiles:
        linewidth = 2.5 if p == 50 else 1.5
        # Add label only for first segment
        first_segment = True
        for _, row in monthly_pct_df.iterrows():
            label = f'Monthly P{p}' if first_segment else None
            ax.hlines(y=row[f'p{p}'], xmin=row['start_date'], xmax=row['end_date'],
                      color=monthly_colors[p], linewidth=linewidth, alpha=0.9,
                      label=label, zorder=3)
            first_segment = False

    # Set y-axis limits
    ax.set_ylim(y_min, y_max)

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.xticks(rotation=45, ha='right')

    # Labels and title
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Ratio (Uniswap Price / Lido Price)', fontsize=12)
    ax.set_title('wstETH/ETH Price Ratio: Monthly Percentiles vs 2-Year Reference\n'
                 'Blue = Actual ratio, Black = 2-year percentiles, Colored = Monthly percentiles',
                 fontsize=14)

    # Legend - split into columns
    ax.legend(loc='upper left', fontsize=8, ncol=2)

    # Grid
    ax.grid(True, alpha=0.3, linestyle='-')
    ax.set_axisbelow(True)

    plt.tight_layout()

    # Save chart
    chart_file = os.path.join(output_dir, "ratio_timeseries_with_percentiles.png")
    plt.savefig(chart_file, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {chart_file}")

    # Calculate monthly percentiles
    print("\nCalculating monthly percentiles...")

    percentile_levels = [0, 10, 25, 50, 75, 90, 100]  # 0=min, 100=max
    months = sorted(all_blocks['month'].unique())

    results = []

    for month in months:
        month_df = all_blocks[all_blocks['month'] == month]
        month_ratios = month_df['ratio'].values

        row = {'month': month, 'num_blocks': len(month_df)}

        # Calculate each percentile of this month's data
        for p in percentile_levels:
            if p == 0:
                month_pct_value = np.min(month_ratios)
                col_name = 'min'
            elif p == 100:
                month_pct_value = np.max(month_ratios)
                col_name = 'max'
            else:
                month_pct_value = np.percentile(month_ratios, p)
                col_name = f'p{p}'

            # Store the actual ratio value
            row[f'{col_name}_ratio'] = month_pct_value

            # Calculate where this value falls in the 2-year distribution
            two_year_pct = (all_ratios < month_pct_value).mean() * 100
            row[f'{col_name}_2yr_pct'] = two_year_pct

        results.append(row)
        print(f"  {month}: {len(month_df):,} blocks, "
              f"p50 ratio={row['p50_ratio']:.6f} -> {row['p50_2yr_pct']:.1f}% in 2yr")

    # Add a row for the 2-year percentile ratios
    two_year_row = {'month': '2yr_ratio', 'num_blocks': len(all_ratios)}
    for p in percentile_levels:
        if p == 0:
            col_name = 'min'
            ratio_val = np.min(all_ratios)
        elif p == 100:
            col_name = 'max'
            ratio_val = np.max(all_ratios)
        else:
            col_name = f'p{p}'
            ratio_val = np.percentile(all_ratios, p)

        two_year_row[f'{col_name}_ratio'] = ratio_val
        two_year_row[f'{col_name}_2yr_pct'] = p  # By definition, p10 of 2yr is at 10%

    results.append(two_year_row)

    # Create output DataFrames
    results_df = pd.DataFrame(results)

    # Save full results
    output_file = os.path.join(output_dir, "monthly_ratio_percentiles.csv")
    results_df.to_csv(output_file, index=False)
    print(f"\nSaved: {output_file}")

    # Create a cleaner summary with just the 2-year percentiles
    summary_cols = ['month', 'num_blocks']
    for p in percentile_levels:
        if p == 0:
            summary_cols.append('min_2yr_pct')
        elif p == 100:
            summary_cols.append('max_2yr_pct')
        else:
            summary_cols.append(f'p{p}_2yr_pct')

    summary_df = results_df[summary_cols].copy()

    # Round percentiles for readability
    for col in summary_df.columns:
        if col.endswith('_2yr_pct'):
            summary_df[col] = summary_df[col].round(1)

    summary_file = os.path.join(output_dir, "monthly_ratio_percentiles_summary.csv")
    summary_df.to_csv(summary_file, index=False)
    print(f"Saved: {summary_file}")

    # Print summary table
    print("\n" + "=" * 70)
    print("2-Year Percentile of Each Month's Ratio Percentiles")
    print("(With forward-fill for blocks without swaps)")
    print("=" * 70)
    print("\nInterpretation: A value of 20% means that month's ratio at that")
    print("percentile was lower than 20% of all ratios in 2024-2025.\n")

    print(summary_df.to_string(index=False))

    # Highlight interesting months
    print("\n" + "=" * 70)
    print("Notable Months (where median ratio was extreme)")
    print("=" * 70)

    low_months = results_df[results_df['p50_2yr_pct'] < 20]
    high_months = results_df[results_df['p50_2yr_pct'] > 80]

    if len(low_months) > 0:
        print("\nLow ratio months (p50 < 20th percentile of 2yr):")
        for _, row in low_months.iterrows():
            print(f"  {row['month']}: median at {row['p50_2yr_pct']:.1f}% of 2yr distribution")

    if len(high_months) > 0:
        print("\nHigh ratio months (p50 > 80th percentile of 2yr):")
        for _, row in high_months.iterrows():
            print(f"  {row['month']}: median at {row['p50_2yr_pct']:.1f}% of 2yr distribution")


if __name__ == "__main__":
    main()
