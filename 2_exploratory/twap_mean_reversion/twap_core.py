#!/usr/bin/env python3
"""
Ratio TWAP Trading Analysis with Visualization.

Calculates rolling TWAP of the ratio (uniswap_price / lido_price) and simulates
a mean-reversion trading strategy based on 5bps deviation from TWAP.

Arguments:
    --twap-days: Number of days for TWAP window (default: 7)
    --threshold-bps: Entry threshold in basis points (default: 5)
    --interpolate-lido: Use 5-day rolling median interpolation for Lido price
                        instead of raw step-wise oracle data
"""

import argparse
import os
import re
from decimal import Decimal
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from datetime import datetime, timedelta

# Chain configuration
CHAIN_CONFIG = {
    'mainnet': {
        'blocks_per_day': 7200,       # ~12 seconds per block
        'swaps_file': 'data/mainnet/wsteth_eth_swaps_sorted.csv',
        'invert_price': False,        # token0=wstETH, token1=WETH → price is ETH/wstETH
    },
    'base': {
        'blocks_per_day': 43200,      # 2 seconds per block
        'swaps_file': 'data/base/aerodrome_wsteth_eth_swaps_sorted.csv',
        'invert_price': True,         # token0=WETH, token1=wstETH → need 1/price for ETH/wstETH
    },
}

# Default for backward compatibility
BLOCKS_PER_DAY = 7200  # ~12 seconds per block on Ethereum mainnet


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


def load_lido_prices_interpolated(lido_file):
    """
    Load Lido data with 5-day rolling median interpolation.

    Instead of step-wise oracle prices, this creates a smooth price curve by:
    1. Identifying daily oracle reports (~12:00 UTC)
    2. Calculating the 5-day rolling median of daily bps changes
    3. Interpolating price linearly between oracle times based on predicted change
    """
    print(f"Loading Lido transfers with interpolation from {lido_file}...")
    df = pd.read_csv(lido_file)
    df['totalPooledEther'] = pd.to_numeric(df['totalPooledEther'], errors='coerce')
    df['totalShares'] = pd.to_numeric(df['totalShares'], errors='coerce')
    df['blockTime'] = pd.to_numeric(df['blockTime'], errors='coerce')
    df['lido_price'] = df['totalPooledEther'] / df['totalShares']
    df = df[df['lido_price'].notna() & (df['lido_price'] > 0)]
    df = df.sort_values('blockTime').reset_index(drop=True)
    df['datetime'] = pd.to_datetime(df['blockTime'], unit='s', utc=True)

    # Identify oracle reports: group by date and find the first price change after ~12:00 UTC
    df['date'] = df['datetime'].dt.date
    df['price_changed'] = df['lido_price'] != df['lido_price'].shift(1)

    # Get the first price change each day (oracle report)
    oracle_reports = df[df['price_changed']].groupby('date').first().reset_index()
    oracle_reports = oracle_reports[['date', 'blockTime', 'lido_price', 'datetime']].copy()
    oracle_reports.columns = ['date', 'timestamp', 'oracle_price', 'oracle_datetime']
    oracle_reports = oracle_reports.sort_values('timestamp').reset_index(drop=True)

    print(f"  Found {len(oracle_reports):,} oracle reports")

    # Calculate daily bps change
    oracle_reports['prev_price'] = oracle_reports['oracle_price'].shift(1)
    oracle_reports['bps_change'] = (
        (oracle_reports['oracle_price'] - oracle_reports['prev_price'])
        / oracle_reports['prev_price'] * 10000
    )

    # Calculate 5-day rolling median of bps changes (for prediction)
    oracle_reports['predicted_bps'] = oracle_reports['bps_change'].shift(1).rolling(5, min_periods=1).median()

    # Fill first few rows with overall median
    overall_median = oracle_reports['bps_change'].median()
    oracle_reports['predicted_bps'] = oracle_reports['predicted_bps'].fillna(overall_median)

    print(f"  Predicted daily change (5d median): {oracle_reports['predicted_bps'].mean():.4f} bps avg")

    # Now create interpolated prices for each timestamp in original data
    # For each timestamp, find which oracle period it's in and interpolate
    timestamps = df['blockTime'].values
    n = len(timestamps)
    interpolated_prices = np.zeros(n)

    oracle_times = oracle_reports['timestamp'].values
    oracle_prices = oracle_reports['oracle_price'].values
    predicted_bps = oracle_reports['predicted_bps'].values

    # For each original timestamp, calculate interpolated price
    print("  Calculating interpolated prices...")
    for i in range(n):
        ts = timestamps[i]

        # Find which oracle period this timestamp falls in
        oracle_idx = np.searchsorted(oracle_times, ts, side='right') - 1
        oracle_idx = max(0, min(oracle_idx, len(oracle_times) - 1))

        if oracle_idx >= len(oracle_times) - 1:
            # After last oracle, use last oracle price
            interpolated_prices[i] = oracle_prices[-1]
        else:
            # Interpolate between current oracle and next
            current_oracle_time = oracle_times[oracle_idx]
            current_oracle_price = oracle_prices[oracle_idx]
            next_oracle_time = oracle_times[oracle_idx + 1]

            # Time fraction since last oracle (0 to 1)
            if next_oracle_time > current_oracle_time:
                time_fraction = (ts - current_oracle_time) / (next_oracle_time - current_oracle_time)
                time_fraction = np.clip(time_fraction, 0, 1)
            else:
                time_fraction = 0

            # Get predicted bps for next oracle (this is the change we're interpolating towards)
            next_predicted_bps = predicted_bps[oracle_idx + 1] if oracle_idx + 1 < len(predicted_bps) else predicted_bps[-1]

            # Interpolated price: current price + (predicted_change * time_fraction)
            predicted_change_decimal = next_predicted_bps / 10000
            interpolated_prices[i] = current_oracle_price * (1 + predicted_change_decimal * time_fraction)

    result = pd.DataFrame({
        'timestamp': timestamps,
        'lido_price': interpolated_prices
    })

    # Verify interpolation
    sample_dates = df['date'].unique()[:5]
    print(f"  Interpolation verification (first 5 days):")
    for date in sample_dates:
        mask = df['date'] == date
        raw_prices = df.loc[mask, 'lido_price'].values
        interp_prices = interpolated_prices[mask]
        print(f"    {date}: raw range [{raw_prices.min():.8f}, {raw_prices.max():.8f}], "
              f"interp range [{interp_prices.min():.8f}, {interp_prices.max():.8f}]")

    print(f"  Created {len(result):,} interpolated Lido price points")
    return result


def get_lido_price_at_time(timestamps, lido_df):
    """Get the last available Lido price before each timestamp."""
    lido_times = lido_df['timestamp'].values
    lido_prices = lido_df['lido_price'].values
    indices = np.searchsorted(lido_times, timestamps, side='right') - 1
    indices = np.clip(indices, 0, len(lido_prices) - 1)
    return lido_prices[indices]


def load_ratio_data(interpolate_lido=False, chain='mainnet'):
    """Load and prepare the ratio data with forward-fill per block.

    Uses a pickle cache for fast reloads. The cache is invalidated when source
    CSV files are newer than the cached file.
    """
    cfg = CHAIN_CONFIG[chain]
    swaps_file = cfg['swaps_file']
    lido_file = "data/lido/lido_transfers_sorted.csv"

    # Check pickle cache
    cache_suffix = f"_{chain}" + ("_interp" if interpolate_lido else "")
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.cache')
    cache_path = os.path.join(cache_dir, f"ratio_data{cache_suffix}.pkl")

    source_files = [swaps_file, lido_file]
    if os.path.exists(cache_path):
        cache_mtime = os.path.getmtime(cache_path)
        sources_mtime = max(os.path.getmtime(f) for f in source_files if os.path.exists(f))
        if cache_mtime > sources_mtime:
            print(f"Loading cached data from {cache_path}...")
            result = pd.read_pickle(cache_path)
            print(f"  Loaded {len(result):,} blocks from cache")
            return result

    # Load Lido prices (with or without interpolation)
    if interpolate_lido:
        lido_df = load_lido_prices_interpolated(lido_file)
    else:
        lido_df = load_lido_prices(lido_file)

    # Load swap data
    print(f"\nLoading swap data from {swaps_file} (chain={chain})...")
    df = pd.read_csv(swaps_file)
    print(f"  Loaded {len(df):,} swaps")

    # Extract block numbers
    print("Extracting block numbers...")
    df['block_number'] = df['transaction'].apply(extract_block_number)

    # Calculate mid price
    print("Calculating mid price from sqrtPriceX96...")
    df['mid_price'] = df['sqrtPriceX96'].apply(sqrt_price_x96_to_price)
    if cfg['invert_price']:
        print("  Inverting price (token0=WETH, token1=wstETH on this chain)")
        df['mid_price'] = 1.0 / df['mid_price'].replace(0, np.nan)

    # Get Lido price at each swap
    print("Getting Lido price at each swap time...")
    df['lido_price'] = get_lido_price_at_time(df['timestamp'].values, lido_df)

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
    block_df = df.loc[last_swap_idx][['block_number', 'timestamp', 'ratio', 'mid_price', 'datetime']].copy()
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
        block_df[['block_number', 'ratio', 'mid_price', 'timestamp']],
        on='block_number',
        how='left'
    )

    # Forward-fill ratio, mid_price, and timestamp
    all_blocks['ratio'] = all_blocks['ratio'].ffill()
    all_blocks['mid_price'] = all_blocks['mid_price'].ffill()
    all_blocks['timestamp'] = all_blocks['timestamp'].ffill()
    all_blocks['datetime'] = pd.to_datetime(all_blocks['timestamp'], unit='s', utc=True)

    # Drop any remaining NaN
    all_blocks = all_blocks.dropna(subset=['ratio'])
    all_blocks = all_blocks.reset_index(drop=True)

    print(f"  Total blocks after forward-fill: {len(all_blocks):,}")

    # Save to pickle cache for fast reloads
    os.makedirs(cache_dir, exist_ok=True)
    all_blocks.to_pickle(cache_path)
    print(f"  Cached to {cache_path}")

    return all_blocks


def calculate_twap_with_outlier_removal(df, window_blocks):
    """
    Calculate rolling TWAP with 1st and 99th percentile outlier removal.

    Uses an efficient approach:
    1. Downsample to every 10th block for calculations (saves 10x computation)
    2. Calculate rolling TWAP on downsampled data
    3. Interpolate back to full resolution

    Args:
        df: DataFrame with 'ratio' column
        window_blocks: Number of blocks for TWAP window

    Returns:
        Series with TWAP values
    """
    print(f"\nCalculating {window_blocks:,}-block rolling TWAP with outlier removal...")

    # Downsample factor - every Nth block
    downsample = 10
    window_downsampled = window_blocks // downsample

    # Get downsampled data
    ratios_full = df['ratio'].values
    ratios = ratios_full[::downsample]
    n = len(ratios)

    print(f"  Downsampled to {n:,} points (factor {downsample})")
    print(f"  Effective window: {window_downsampled:,} points")

    twap_downsampled = np.full(n, np.nan)

    # Use pandas rolling for efficiency with custom percentile trimming
    # First, calculate rolling percentiles
    ratio_series = pd.Series(ratios)

    print("  Calculating rolling percentiles...")
    rolling = ratio_series.rolling(window=window_downsampled, min_periods=window_downsampled)
    p1_rolling = rolling.quantile(0.01)
    p99_rolling = rolling.quantile(0.99)

    print("  Calculating trimmed mean...")
    # Now calculate trimmed mean for each window
    for i in range(window_downsampled, n):
        if i % 50000 == 0:
            print(f"    Processing point {i:,}/{n:,}...")

        window = ratios[i - window_downsampled:i]
        p1 = p1_rolling.iloc[i]
        p99 = p99_rolling.iloc[i]

        # Filter outliers
        mask = (window >= p1) & (window <= p99)
        filtered = window[mask]

        if len(filtered) > 0:
            twap_downsampled[i] = np.mean(filtered)
        else:
            twap_downsampled[i] = np.mean(window)

    # Interpolate back to full resolution
    print("  Interpolating to full resolution...")
    indices_downsampled = np.arange(0, len(ratios_full), downsample)
    indices_full = np.arange(len(ratios_full))

    # Use linear interpolation
    twap_full = np.interp(indices_full, indices_downsampled, twap_downsampled)

    # Set initial values to NaN (before we have enough data)
    twap_full[:window_blocks] = np.nan

    print(f"  TWAP calculation complete")
    return pd.Series(twap_full, index=df.index)


def analyze_signals_and_trades(df, threshold_bps=5, exec_delay=1):
    """
    Analyze block signals, entry signals, and simulate mean-reversion trades.

    Block signal: Any block where ratio is outside the threshold bands
    Entry signal: First crossing into signal zone before crossing back out
    Trade: Entry signal that mean-reverts to TWAP

    Signal detection uses RATIO (uniswap_price / lido_price) vs TWAP of ratio.
    Return calculation uses actual UNISWAP MID PRICE for accurate PnL.

    Args:
        exec_delay: Number of blocks after signal to use for execution price.
                    0 = same block (optimistic), 1 = next block (realistic).

    Returns:
        Tuple of (trades, entry_signals, block_signals_df)
    """
    print(f"\nAnalyzing signals and trades with {threshold_bps}bps threshold (exec_delay={exec_delay})...")

    ratios = df['ratio'].values
    mid_prices = df['mid_price'].values  # For return calculation
    twap = df['twap'].values
    blocks = df['block_number'].values
    timestamps = df['timestamp'].values
    datetimes = df['datetime'].values

    threshold = threshold_bps / 10000  # Convert bps to decimal

    # Track block signals (blocks outside threshold)
    block_signals = []  # List of dicts with block info and direction

    # Track entry signals (first crossing into signal zone)
    entry_signals = []

    # Track completed trades
    trades = []

    # State tracking
    position = None  # None, 'long', or 'short'
    in_signal_zone = None  # None, 'above', or 'below'
    entry_block_idx = None
    entry_ratio = None
    entry_mid_price = None
    entry_twap = None
    signal_start_idx = None
    signal_start_ratio = None
    signal_start_twap = None

    n = len(ratios)

    for i in range(1, n):
        if np.isnan(twap[i]):
            continue

        current_ratio = ratios[i]
        current_twap = twap[i]
        upper_band = current_twap * (1 + threshold)
        lower_band = current_twap * (1 - threshold)

        # Check if current block is a signal block
        is_above = current_ratio > upper_band
        is_below = current_ratio < lower_band

        if is_above:
            block_signals.append({
                'block_idx': i,
                'block_number': blocks[i],
                'timestamp': timestamps[i],
                'datetime': datetimes[i],
                'ratio': current_ratio,
                'twap': current_twap,
                'direction': 'short'  # Above TWAP = short signal
            })
        elif is_below:
            block_signals.append({
                'block_idx': i,
                'block_number': blocks[i],
                'timestamp': timestamps[i],
                'datetime': datetimes[i],
                'ratio': current_ratio,
                'twap': current_twap,
                'direction': 'long'  # Below TWAP = long signal
            })

        # Track entry signals (crossing into signal zone)
        if in_signal_zone is None:
            if is_above:
                in_signal_zone = 'above'
                signal_start_idx = i
                signal_start_ratio = current_ratio
                signal_start_twap = current_twap
            elif is_below:
                in_signal_zone = 'below'
                signal_start_idx = i
                signal_start_ratio = current_ratio
                signal_start_twap = current_twap
        else:
            # Check if we've exited the signal zone (back within bands)
            in_bands = not is_above and not is_below

            # For 'above' zone, exit when ratio <= upper_band
            # For 'below' zone, exit when ratio >= lower_band
            if in_signal_zone == 'above' and not is_above:
                # Exited above zone - record entry signal
                entry_signals.append({
                    'entry_block_idx': signal_start_idx,
                    'exit_block_idx': i,
                    'entry_block': blocks[signal_start_idx],
                    'exit_block': blocks[i],
                    'entry_timestamp': timestamps[signal_start_idx],
                    'exit_timestamp': timestamps[i],
                    'entry_datetime': datetimes[signal_start_idx],
                    'exit_datetime': datetimes[i],
                    'entry_ratio': signal_start_ratio,
                    'exit_ratio': current_ratio,
                    'entry_twap': signal_start_twap,
                    'exit_twap': current_twap,
                    'direction': 'short',
                    'mean_reverted': current_ratio <= current_twap,
                })
                in_signal_zone = None
                # Check if we immediately enter opposite zone
                if is_below:
                    in_signal_zone = 'below'
                    signal_start_idx = i
                    signal_start_ratio = current_ratio
                    signal_start_twap = current_twap

            elif in_signal_zone == 'below' and not is_below:
                # Exited below zone - record entry signal
                entry_signals.append({
                    'entry_block_idx': signal_start_idx,
                    'exit_block_idx': i,
                    'exit_block': blocks[i],
                    'entry_block': blocks[signal_start_idx],
                    'entry_timestamp': timestamps[signal_start_idx],
                    'exit_timestamp': timestamps[i],
                    'entry_datetime': datetimes[signal_start_idx],
                    'exit_datetime': datetimes[i],
                    'entry_ratio': signal_start_ratio,
                    'exit_ratio': current_ratio,
                    'entry_twap': signal_start_twap,
                    'exit_twap': current_twap,
                    'direction': 'long',
                    'mean_reverted': current_ratio >= current_twap,
                })
                in_signal_zone = None
                # Check if we immediately enter opposite zone
                if is_above:
                    in_signal_zone = 'above'
                    signal_start_idx = i
                    signal_start_ratio = current_ratio
                    signal_start_twap = current_twap

        # Trading logic - signal detection uses ratio, return calculation uses mid_price
        current_mid_price = mid_prices[i]

        if position is None:
            if is_above:
                exec_idx = min(i + exec_delay, n - 1)
                position = 'short'
                entry_block_idx = i
                entry_ratio = current_ratio
                entry_mid_price = mid_prices[exec_idx]
                entry_twap = current_twap
            elif is_below:
                exec_idx = min(i + exec_delay, n - 1)
                position = 'long'
                entry_block_idx = i
                entry_ratio = current_ratio
                entry_mid_price = mid_prices[exec_idx]
                entry_twap = current_twap
        else:
            if position == 'short' and current_ratio <= current_twap:
                exec_idx = min(i + exec_delay, n - 1)
                exit_ratio = current_ratio
                exit_mid_price = mid_prices[exec_idx]
                exit_twap = current_twap
                # Return calculation uses actual Uniswap mid prices
                # Short: sell high, buy low -> (entry - exit) / entry
                bps_return = (entry_mid_price - exit_mid_price) / entry_mid_price * 10000

                trades.append({
                    'entry_block_idx': entry_block_idx,
                    'exit_block_idx': i,
                    'entry_block': blocks[entry_block_idx],
                    'exit_block': blocks[i],
                    'entry_timestamp': timestamps[entry_block_idx],
                    'exit_timestamp': timestamps[i],
                    'entry_datetime': datetimes[entry_block_idx],
                    'exit_datetime': datetimes[i],
                    'entry_ratio': entry_ratio,
                    'exit_ratio': exit_ratio,
                    'entry_mid_price': entry_mid_price,
                    'exit_mid_price': exit_mid_price,
                    'entry_twap': entry_twap,
                    'exit_twap': exit_twap,
                    'direction': 'short',
                    'bps_return': bps_return,
                    'duration_seconds': timestamps[i] - timestamps[entry_block_idx],
                })
                position = None

            elif position == 'long' and current_ratio >= current_twap:
                exec_idx = min(i + exec_delay, n - 1)
                exit_ratio = current_ratio
                exit_mid_price = mid_prices[exec_idx]
                exit_twap = current_twap
                # Return calculation uses actual Uniswap mid prices
                # Long: buy low, sell high -> (exit - entry) / entry
                bps_return = (exit_mid_price - entry_mid_price) / entry_mid_price * 10000

                trades.append({
                    'entry_block_idx': entry_block_idx,
                    'exit_block_idx': i,
                    'entry_block': blocks[entry_block_idx],
                    'exit_block': blocks[i],
                    'entry_timestamp': timestamps[entry_block_idx],
                    'exit_timestamp': timestamps[i],
                    'entry_datetime': datetimes[entry_block_idx],
                    'exit_datetime': datetimes[i],
                    'entry_ratio': entry_ratio,
                    'exit_ratio': exit_ratio,
                    'entry_mid_price': entry_mid_price,
                    'exit_mid_price': exit_mid_price,
                    'entry_twap': entry_twap,
                    'exit_twap': exit_twap,
                    'direction': 'long',
                    'bps_return': bps_return,
                    'duration_seconds': timestamps[i] - timestamps[entry_block_idx],
                })
                position = None

    # Create block signals dataframe
    block_signals_df = pd.DataFrame(block_signals) if block_signals else pd.DataFrame()

    print(f"  Block signals: {len(block_signals):,}")
    print(f"  Entry signals: {len(entry_signals)}")
    print(f"  Completed trades: {len(trades)}")

    return trades, entry_signals, block_signals_df


def calculate_monthly_stats_for_subset(trades_df, entry_signals_df, block_signals_df, months, direction_filter=None):
    """Calculate statistics for a subset of trades grouped by month."""
    monthly_stats = []

    for month in months:
        # Filter by direction if specified
        if direction_filter:
            month_trades = trades_df[(trades_df['entry_month'] == month) &
                                     (trades_df['direction'] == direction_filter)]
            month_entry_signals = entry_signals_df[(entry_signals_df['entry_month'] == month) &
                                                    (entry_signals_df['direction'] == direction_filter)]
            month_block_signals = block_signals_df[(block_signals_df['month'] == month) &
                                                    (block_signals_df['direction'] == direction_filter)]
        else:
            month_trades = trades_df[trades_df['entry_month'] == month]
            month_entry_signals = entry_signals_df[entry_signals_df['entry_month'] == month]
            month_block_signals = block_signals_df[block_signals_df['month'] == month]

        n_block_signals = len(month_block_signals)
        n_entry_signals = len(month_entry_signals)
        n_trades = len(month_trades)

        if n_trades == 0:
            monthly_stats.append({
                'month': month,
                'n_block_signals': n_block_signals,
                'n_entry_signals': n_entry_signals,
                'n_trades': 0,
                'avg_bps': np.nan,
                'median_bps': np.nan,
                'annualized_pct': 0,
                'avg_duration_min': np.nan,
                'median_duration_min': np.nan,
                'pct_positive': np.nan,
            })
        else:
            avg_bps = month_trades['bps_return'].mean()
            median_bps = month_trades['bps_return'].median()
            avg_duration = month_trades['duration_minutes'].mean()
            median_duration = month_trades['duration_minutes'].median()
            pct_positive = (month_trades['bps_return'] > 0).mean() * 100

            # Annualized return calculation
            total_bps = month_trades['bps_return'].sum()
            annualized_return = total_bps * 12 / 10000 * 100

            monthly_stats.append({
                'month': month,
                'n_block_signals': n_block_signals,
                'n_entry_signals': n_entry_signals,
                'n_trades': n_trades,
                'avg_bps': avg_bps,
                'median_bps': median_bps,
                'annualized_pct': annualized_return,
                'avg_duration_min': avg_duration,
                'median_duration_min': median_duration,
                'pct_positive': pct_positive,
            })

    return pd.DataFrame(monthly_stats)


def calculate_monthly_stats(trades, entry_signals, block_signals_df):
    """Calculate statistics grouped by entry month, including breakdowns by direction."""
    # Prepare trades dataframe
    if trades:
        trades_df = pd.DataFrame(trades)
        trades_df['entry_month'] = pd.to_datetime(trades_df['entry_datetime']).dt.strftime('%Y-%m')
        trades_df['duration_minutes'] = trades_df['duration_seconds'] / 60
    else:
        trades_df = pd.DataFrame(columns=['entry_month', 'direction', 'bps_return', 'duration_minutes'])

    # Prepare entry signals dataframe
    if entry_signals:
        entry_signals_df = pd.DataFrame(entry_signals)
        entry_signals_df['entry_month'] = pd.to_datetime(entry_signals_df['entry_datetime']).dt.strftime('%Y-%m')
    else:
        entry_signals_df = pd.DataFrame(columns=['entry_month', 'direction'])

    # Prepare block signals dataframe
    if len(block_signals_df) > 0:
        block_signals_df = block_signals_df.copy()
        block_signals_df['month'] = pd.to_datetime(block_signals_df['datetime']).dt.strftime('%Y-%m')
    else:
        block_signals_df = pd.DataFrame(columns=['month', 'direction'])

    # Get all months from all sources
    all_months = set()
    if len(trades_df) > 0:
        all_months.update(trades_df['entry_month'].unique())
    if len(entry_signals_df) > 0:
        all_months.update(entry_signals_df['entry_month'].unique())
    if len(block_signals_df) > 0:
        all_months.update(block_signals_df['month'].unique())
    all_months = sorted(all_months)

    if not all_months:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Overall stats
    overall_stats = calculate_monthly_stats_for_subset(trades_df, entry_signals_df, block_signals_df, all_months)

    # Short trades (above TWAP)
    short_stats = calculate_monthly_stats_for_subset(trades_df, entry_signals_df, block_signals_df, all_months, 'short')

    # Long trades (below TWAP)
    long_stats = calculate_monthly_stats_for_subset(trades_df, entry_signals_df, block_signals_df, all_months, 'long')

    return overall_stats, short_stats, long_stats


def create_visualization(df, trades, entry_signals, stats_tuple, twap_days, threshold_bps, output_dir, exec_delay=1, dpi=150):
    """Create visualization with trade markers and stats tables."""
    print("\nCreating visualization...")

    overall_stats, short_stats, long_stats = stats_tuple

    # Downsample for main line plotting (every 100th block).
    # If df.attrs has pre-computed percentiles, it's already downsampled by the caller.
    if 'ratio_p01' in df.attrs:
        plot_df = df
        y_min = df.attrs['ratio_p01']
        y_max = df.attrs['ratio_p999']
    else:
        plot_df = df.iloc[::100].copy()
        y_min = np.percentile(df['ratio'].dropna(), 0.1)
        y_max = np.percentile(df['ratio'].dropna(), 99.9)

    # Create figure with space for stats tables (3 panels)
    fig = plt.figure(figsize=(24, 22))

    # Create gridspec for chart and 3 tables
    gs = fig.add_gridspec(4, 1, height_ratios=[4, 1, 1, 1], hspace=0.08)
    ax = fig.add_subplot(gs[0])
    ax_table_overall = fig.add_subplot(gs[1])
    ax_table_short = fig.add_subplot(gs[2])
    ax_table_long = fig.add_subplot(gs[3])
    ax_table_overall.axis('off')
    ax_table_short.axis('off')
    ax_table_long.axis('off')

    # Plot the actual ratio as a continuous line
    ax.plot(plot_df['datetime'], plot_df['ratio'],
            linewidth=0.3, color='#2196F3', alpha=0.6, label='Ratio', zorder=1)

    # Plot TWAP and bands (downsampled)
    ax.plot(plot_df['datetime'], plot_df['twap'],
            linewidth=0.8, color='gray', alpha=0.8, label=f'{twap_days}d TWAP', zorder=2)

    threshold = threshold_bps / 10000
    ax.plot(plot_df['datetime'], plot_df['twap'] * (1 + threshold),
            linewidth=0.5, color='lightgreen', alpha=0.8,
            label=f'+{threshold_bps}bps', zorder=2)
    ax.plot(plot_df['datetime'], plot_df['twap'] * (1 - threshold),
            linewidth=0.5, color='lightcoral', alpha=0.8,
            label=f'-{threshold_bps}bps', zorder=2)

    # Find entry signals that did NOT result in trades (non-mean-reverting)
    trade_entry_blocks = set()
    if trades:
        trades_df = pd.DataFrame(trades)
        trade_entry_blocks = set(trades_df['entry_block_idx'].tolist())

    # Plot entry signals that didn't become trades (light crosses)
    if entry_signals:
        entry_signals_df = pd.DataFrame(entry_signals)

        # Filter to only non-trade entry signals
        non_trade_signals = entry_signals_df[~entry_signals_df['entry_block_idx'].isin(trade_entry_blocks)]

        # Long signals (below TWAP) - light coral crosses
        long_signals = non_trade_signals[non_trade_signals['direction'] == 'long']
        if len(long_signals) > 0:
            ax.scatter(pd.to_datetime(long_signals['entry_datetime']),
                      long_signals['entry_ratio'],
                      s=20, c='lightcoral', marker='x', zorder=4, alpha=0.6,
                      linewidths=0.8, label=f'Long signal (no trade) ({len(long_signals)})')

        # Short signals (above TWAP) - light green crosses
        short_signals = non_trade_signals[non_trade_signals['direction'] == 'short']
        if len(short_signals) > 0:
            ax.scatter(pd.to_datetime(short_signals['entry_datetime']),
                      short_signals['entry_ratio'],
                      s=20, c='lightgreen', marker='x', zorder=4, alpha=0.6,
                      linewidths=0.8, label=f'Short signal (no trade) ({len(short_signals)})')

    # Plot trade markers
    if trades:
        trades_df = pd.DataFrame(trades)

        # Long trades (entered below TWAP) - red
        long_trades = trades_df[trades_df['direction'] == 'long']
        if len(long_trades) > 0:
            # Entry points - solid red dots
            ax.scatter(pd.to_datetime(long_trades['entry_datetime']),
                      long_trades['entry_ratio'],
                      s=15, c='red', marker='o', zorder=5, alpha=0.8,
                      label=f'Long entry ({len(long_trades)})')
            # Exit points - empty red dots
            ax.scatter(pd.to_datetime(long_trades['exit_datetime']),
                      long_trades['exit_ratio'],
                      s=15, facecolors='none', edgecolors='red', marker='o',
                      linewidths=0.8, zorder=5, alpha=0.8)

        # Short trades (entered above TWAP) - green
        short_trades = trades_df[trades_df['direction'] == 'short']
        if len(short_trades) > 0:
            # Entry points - solid green dots
            ax.scatter(pd.to_datetime(short_trades['entry_datetime']),
                      short_trades['entry_ratio'],
                      s=15, c='green', marker='o', zorder=5, alpha=0.8,
                      label=f'Short entry ({len(short_trades)})')
            # Exit points - empty green dots
            ax.scatter(pd.to_datetime(short_trades['exit_datetime']),
                      short_trades['exit_ratio'],
                      s=15, facecolors='none', edgecolors='green', marker='o',
                      linewidths=0.8, zorder=5, alpha=0.8)

    # Set y-axis limits
    ax.set_ylim(y_min, y_max)

    # Format x-axis
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    # Labels and title
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Ratio (Uniswap Price / Lido Price)', fontsize=12)
    ax.set_title(f'wstETH/ETH Ratio: {twap_days}-Day TWAP Mean Reversion Strategy ({threshold_bps}bps threshold)\n'
                 f'Blue = Ratio, Gray = TWAP, Green/Red bands = ±{threshold_bps}bps\n'
                 f'Dots: Solid = Trade Entry, Empty = Trade Exit | Crosses = Entry Signal (no trade)\n'
                 f'Green = Short (above TWAP), Red = Long (below TWAP)',
                 fontsize=14)

    # Legend
    ax.legend(loc='upper left', fontsize=8, ncol=2)

    # Grid
    ax.grid(True, alpha=0.3, linestyle='-')
    ax.set_axisbelow(True)

    # Helper function to create a stats table
    def create_stats_table(ax_tbl, stats_df, title, title_color='black'):
        if len(stats_df) == 0:
            return

        # Transpose for display (months as columns)
        stats_display = stats_df.set_index('month').T

        # Format the values - updated row labels with new metrics
        row_labels = [
            'Block Signals',
            'Entry Signals',
            'Trades',
            'Avg Return (bps)',
            'Median Return (bps)',
            'Annualized (%)',
            'Avg Duration (min)',
            'Median Duration (min)',
            'Win Rate (%)'
        ]

        # Create formatted data
        table_data = []
        for idx, row in enumerate(stats_display.values):
            formatted_row = []
            for val in row:
                if pd.isna(val):
                    formatted_row.append('-')
                elif idx in [0, 1, 2]:  # block signals, entry signals, n_trades
                    formatted_row.append(f'{int(val):,}')
                elif idx in [3, 4]:  # bps
                    formatted_row.append(f'{val:.2f}')
                elif idx == 5:  # annualized
                    formatted_row.append(f'{val:.1f}%')
                elif idx in [6, 7]:  # duration
                    formatted_row.append(f'{val:.1f}')
                else:  # pct_positive
                    formatted_row.append(f'{val:.1f}%')
            table_data.append(formatted_row)

        # Create table
        table = ax_tbl.table(
            cellText=table_data,
            rowLabels=row_labels,
            colLabels=stats_display.columns.tolist(),
            cellLoc='center',
            rowLoc='right',
            loc='center',
            bbox=[0.05, 0.05, 0.9, 0.85]
        )

        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1, 1.3)

        # Color header cells
        for j, col in enumerate(stats_display.columns):
            table[(0, j)].set_facecolor('#E6E6E6')
            table[(0, j)].set_text_props(weight='bold', fontsize=6)

        # Color row labels
        for i in range(len(row_labels)):
            table[(i + 1, -1)].set_facecolor('#F0F0F0')

        ax_tbl.set_title(title, fontsize=10, pad=5, color=title_color, weight='bold')

    # Create all three tables
    if len(overall_stats) > 0:
        create_stats_table(ax_table_overall, overall_stats,
                          'ALL SIGNALS - Monthly Statistics (by entry month)')
    if len(short_stats) > 0:
        create_stats_table(ax_table_short, short_stats,
                          'SHORT SIGNALS (Above TWAP) - Monthly Statistics', title_color='green')
    if len(long_stats) > 0:
        create_stats_table(ax_table_long, long_stats,
                          'LONG SIGNALS (Below TWAP) - Monthly Statistics', title_color='red')

    # Save high-resolution - include threshold in filename
    output_file = os.path.join(output_dir, f"ratio_twap_{twap_days}d_{int(threshold_bps)}bps_d{exec_delay}_trading.png")
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_file}")

    return output_file


def main():
    parser = argparse.ArgumentParser(description='Ratio TWAP Trading Analysis')
    parser.add_argument('--twap-days', type=int, default=7,
                        help='Number of days for TWAP window (default: 7)')
    parser.add_argument('--threshold-bps', type=float, default=5,
                        help='Entry threshold in basis points (default: 5)')
    parser.add_argument('--interpolate-lido', action='store_true',
                        help='Use 5-day rolling median interpolation for Lido price')
    parser.add_argument('--exec-delay', type=int, default=1,
                        help='Blocks after signal for execution price (0=same block, 1=next block, default: 1)')
    args = parser.parse_args()

    twap_days = args.twap_days
    threshold_bps = args.threshold_bps
    interpolate_lido = args.interpolate_lido
    exec_delay = args.exec_delay
    window_blocks = twap_days * BLOCKS_PER_DAY

    # Set output directory based on interpolation mode
    if interpolate_lido:
        output_dir = "2_exploratory/twap_mean_reversion/output_price_interpolate_lido"
    else:
        output_dir = "2_exploratory/twap_mean_reversion/output_price/ratio_twap_trading_analysis"
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 70)
    print(f"Ratio TWAP Trading Analysis")
    print(f"TWAP Window: {twap_days} days ({window_blocks:,} blocks)")
    print(f"Entry Threshold: {threshold_bps} bps")
    print(f"Execution Delay: {exec_delay} block(s)")
    print(f"Lido Price Mode: {'Interpolated (5d rolling median)' if interpolate_lido else 'Raw (step-wise)'}")
    print("=" * 70)

    # Load data
    df = load_ratio_data(interpolate_lido=interpolate_lido)

    # Calculate TWAP
    df['twap'] = calculate_twap_with_outlier_removal(df, window_blocks)

    # Analyze signals and simulate trading
    trades, entry_signals, block_signals_df = analyze_signals_and_trades(df, threshold_bps, exec_delay)

    # Calculate monthly stats (returns tuple of overall, short, long)
    stats_tuple = calculate_monthly_stats(trades, entry_signals, block_signals_df)
    overall_stats, short_stats, long_stats = stats_tuple

    # Print summary
    print("\n" + "=" * 70)
    print("SIGNAL & TRADING SUMMARY")
    print("=" * 70)

    print(f"\nBlock signals: {len(block_signals_df):,}")
    print(f"Entry signals: {len(entry_signals)}")
    print(f"Completed trades: {len(trades)}")

    if trades:
        trades_df = pd.DataFrame(trades)
        print(f"\nTrade breakdown:")
        print(f"  Long trades (below TWAP): {len(trades_df[trades_df['direction'] == 'long'])}")
        print(f"  Short trades (above TWAP): {len(trades_df[trades_df['direction'] == 'short'])}")
        print(f"\nTrade statistics:")
        print(f"  Avg return: {trades_df['bps_return'].mean():.2f} bps")
        print(f"  Median return: {trades_df['bps_return'].median():.2f} bps")
        print(f"  Total return: {trades_df['bps_return'].sum():.2f} bps")
        print(f"  Win rate: {(trades_df['bps_return'] > 0).mean() * 100:.1f}%")
        print(f"  Avg duration: {trades_df['duration_seconds'].mean() / 60:.1f} minutes")
        print(f"  Median duration: {trades_df['duration_seconds'].median() / 60:.1f} minutes")

    if len(overall_stats) > 0:
        print("\n" + "-" * 70)
        print("MONTHLY STATISTICS (ALL)")
        print("-" * 70)
        print(overall_stats.to_string(index=False))

    # Create visualization
    output_file = create_visualization(df, trades, entry_signals, stats_tuple, twap_days,
                                       threshold_bps, output_dir, exec_delay)

    # Save trades to CSV - include threshold in filename
    if trades:
        trades_csv = os.path.join(output_dir, f"twap_{twap_days}d_{int(threshold_bps)}bps_d{exec_delay}_trades.csv")
        pd.DataFrame(trades).to_csv(trades_csv, index=False)
        print(f"\nSaved trades: {trades_csv}")

    # Save entry signals to CSV
    if entry_signals:
        signals_csv = os.path.join(output_dir, f"twap_{twap_days}d_{int(threshold_bps)}bps_d{exec_delay}_entry_signals.csv")
        pd.DataFrame(entry_signals).to_csv(signals_csv, index=False)
        print(f"Saved entry signals: {signals_csv}")

    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)


if __name__ == "__main__":
    main()
