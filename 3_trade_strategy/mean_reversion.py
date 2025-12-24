#!/usr/bin/env python3
"""
Mean reversion trading strategy for wstETH/ETH.

Key features:
- Uses ratio (lido_price/uniswap_price) as signal to remove drift
- Uses actual uniswap_price for trade entry/exit P&L calculation
- Percentile-based strategy with configurable thresholds (90/10, 95/5, 98/2)
- Outlier removal for historical percentile calculation
- Floor in bps from mean to filter small trades
- Records both trade signals and actual trades placed
- Tracks APY per calendar month
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from collections import defaultdict

from utils import print_trade_statistics, plot_trading_signals, save_trades_with_stats


def load_data(file_path, start_date=None):
    """
    Load minute-level CSV and prepare for simulation.

    Args:
        file_path: Path to CSV file
        start_date: Optional start date to filter data (format: YYYY-MM-DD)
    """
    df = pd.read_csv(file_path)
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    df.sort_values('datetime', inplace=True)
    df.set_index('datetime', inplace=True)

    # Filter by start date if provided
    if start_date:
        df = df[df.index >= start_date]
        print(f"Filtered data from {start_date}")

    # Signal is the ratio (removes drift from lido staking rewards)
    df['signal'] = df['lido_price'] / df['uniswap_price']

    return df


def remove_outliers(series, n_std=3):
    """
    Remove outliers from a series using n standard deviations.
    Returns a series with outliers replaced by NaN.
    """
    mean = series.mean()
    std = series.std()
    lower = mean - n_std * std
    upper = mean + n_std * std
    return series.where((series >= lower) & (series <= upper))


def compute_rolling_percentiles_with_outlier_removal(df, horizon_days, upper_pct, lower_pct, n_std=3):
    """
    Compute rolling percentiles after removing outliers from historical data.
    The current value is NOT used in the outlier removal calculation.

    Args:
        df: DataFrame with 'signal' column
        horizon_days: Rolling window in days (time horizon for historical data)
        upper_pct: Upper percentile (e.g., 95 for 95th percentile)
        lower_pct: Lower percentile (e.g., 5 for 5th percentile)
        n_std: Number of standard deviations for outlier removal

    Returns:
        DataFrame with added columns: mu, sigma, upper_pct, lower_pct, volatility, signal_percentile,
        volatility_1y, volatility_1y_percentile
    """
    df = df.copy()
    window = f"{horizon_days}D"

    # First compute rolling mean and std for outlier detection
    rolling_mean = df['signal'].rolling(window).mean()
    rolling_std = df['signal'].rolling(window).std()

    # Create a mask for non-outlier values based on rolling statistics
    # Shift by 1 to exclude current value from the calculation
    lower_bound = rolling_mean.shift(1) - n_std * rolling_std.shift(1)
    upper_bound = rolling_mean.shift(1) + n_std * rolling_std.shift(1)

    # Create cleaned signal (outliers replaced with NaN) for percentile calculation
    signal_cleaned = df['signal'].copy()
    outlier_mask = (signal_cleaned < lower_bound) | (signal_cleaned > upper_bound)
    signal_cleaned[outlier_mask] = np.nan

    # Compute rolling statistics on cleaned data
    df['mu'] = signal_cleaned.rolling(window, min_periods=1).mean()
    df['sigma'] = signal_cleaned.rolling(window, min_periods=1).std()
    df['upper_pct'] = signal_cleaned.rolling(window, min_periods=1).quantile(upper_pct / 100.0)
    df['lower_pct'] = signal_cleaned.rolling(window, min_periods=1).quantile(lower_pct / 100.0)

    # Volatility: rolling std of signal over horizon (annualized by multiplying by sqrt of periods per year)
    # For now, just use the raw rolling std as a volatility measure
    df['volatility'] = df['signal'].rolling(window, min_periods=1).std()

    # 1-year volatility: rolling std over 365 days
    df['volatility_1y'] = df['signal'].rolling('365D', min_periods=1).std()

    # Compute rolling percentile rank of current signal value
    # This gives us the percentile of the current signal within its rolling window
    def rolling_percentile_rank(series, window_days):
        """Compute what percentile the current value is within the rolling window."""
        result = []
        for i in range(len(series)):
            current_val = series.iloc[i]
            if pd.isna(current_val):
                result.append(np.nan)
                continue
            # Get window data
            current_time = series.index[i]
            window_start = current_time - pd.Timedelta(days=window_days)
            window_data = series[(series.index >= window_start) & (series.index <= current_time)]
            window_data = window_data.dropna()
            if len(window_data) < 2:
                result.append(50.0)  # Default to median if insufficient data
            else:
                # Percentile rank: what percent of values are <= current value
                pct_rank = (window_data <= current_val).sum() / len(window_data) * 100
                result.append(pct_rank)
        return pd.Series(result, index=series.index)

    df['signal_percentile'] = rolling_percentile_rank(df['signal'], horizon_days)

    # Also compute bps diff from mean for each row
    df['bps_diff_from_mean'] = ((df['signal'] - df['mu']) / df['mu']).abs() * 10000

    # Compute 1-year volatility percentile (what percentile is current volatility within past year)
    df['volatility_1y_percentile'] = rolling_percentile_rank(df['volatility_1y'], 365)

    return df


def simulate_trades(df, horizon_days, upper_pct, lower_pct, floor_bps):
    """
    Simulate trades over the entire dataset using percentile-based strategy.

    Strategy:
    - BUY wstETH (long) when ratio > upper percentile (wstETH is cheap relative to lido)
    - SELL wstETH (short) when ratio < lower percentile (wstETH is expensive relative to lido)
    - Exit when price reverts to mean
    - Only place trade if distance from mean > floor_bps

    Args:
        df: DataFrame with signal, mu, sigma, upper_pct, lower_pct columns
        horizon_days: Historical lookback period in days (for reference)
        upper_pct: Upper percentile threshold (e.g., 95)
        lower_pct: Lower percentile threshold (e.g., 5)
        floor_bps: Minimum distance from mean in basis points to place trade

    Returns:
        trades: List of executed trades
        signals: List of all trade signals (including filtered ones)
        df: DataFrame with trading data
    """
    trades = []
    signals = []
    position = None
    entry_time = None
    entry_signal = None
    entry_uniswap_price = None
    entry_lido_price = None
    entry_signal_percentile = None
    entry_bps_diff = None
    entry_volatility = None
    entry_mu = None

    floor_ratio = floor_bps / 10000.0  # Convert bps to ratio

    for current_time, row in df.iterrows():
        mu = row['mu']
        sigma = row['sigma']
        upper_threshold = row['upper_pct']
        lower_threshold = row['lower_pct']

        if pd.isna(mu) or pd.isna(sigma) or pd.isna(upper_threshold) or pd.isna(lower_threshold):
            continue
        if sigma == 0:
            continue

        current_signal = row['signal']
        current_uniswap_price = row['uniswap_price']
        current_lido_price = row['lido_price']

        # Skip if prices are invalid (NaN, zero, or infinity)
        if pd.isna(current_uniswap_price) or current_uniswap_price == 0 or np.isinf(current_uniswap_price):
            continue
        if pd.isna(current_lido_price) or current_lido_price == 0 or np.isinf(current_lido_price):
            continue
        if pd.isna(current_signal) or np.isinf(current_signal):
            continue

        # Entry signals
        if position is None:
            # Check for long signal (ratio above upper percentile)
            if current_signal > upper_threshold:
                distance_from_mean = abs(current_signal - mu) / mu if mu != 0 else 0
                distance_from_threshold = abs(current_signal - upper_threshold) / upper_threshold if upper_threshold != 0 else 0

                signal_entry = {
                    'time': current_time,
                    'signal_type': 'long',
                    'trigger_reason': f'ratio {current_signal:.6f} > upper_pct {upper_threshold:.6f}',
                    'ratio': current_signal,
                    'upper_threshold': upper_threshold,
                    'lower_threshold': lower_threshold,
                    'mean': mu,
                    'sigma': sigma,
                    'distance_from_mean_bps': distance_from_mean * 10000,
                    'distance_from_threshold_bps': distance_from_threshold * 10000,
                    'floor_bps': floor_bps,
                    'floor_check': f'{distance_from_mean * 10000:.2f} bps vs {floor_bps} bps floor',
                    'uniswap_price': current_uniswap_price,
                    'lido_price': current_lido_price,
                    'placed': False,
                    'filter_reason': ''
                }

                if distance_from_mean >= floor_ratio:
                    signal_entry['placed'] = True
                    position = 'long'
                    entry_time = current_time
                    entry_signal = current_signal
                    entry_uniswap_price = current_uniswap_price
                    entry_lido_price = current_lido_price
                    entry_signal_percentile = row.get('signal_percentile', np.nan)
                    entry_bps_diff = distance_from_mean * 10000
                    entry_volatility = row.get('volatility', np.nan)
                    entry_mu = mu
                else:
                    signal_entry['filter_reason'] = f'below floor: {distance_from_mean * 10000:.2f} < {floor_bps} bps'

                signals.append(signal_entry)

            # Check for short signal (ratio below lower percentile)
            elif current_signal < lower_threshold:
                distance_from_mean = abs(current_signal - mu) / mu if mu != 0 else 0
                distance_from_threshold = abs(current_signal - lower_threshold) / lower_threshold if lower_threshold != 0 else 0

                signal_entry = {
                    'time': current_time,
                    'signal_type': 'short',
                    'trigger_reason': f'ratio {current_signal:.6f} < lower_pct {lower_threshold:.6f}',
                    'ratio': current_signal,
                    'upper_threshold': upper_threshold,
                    'lower_threshold': lower_threshold,
                    'mean': mu,
                    'sigma': sigma,
                    'distance_from_mean_bps': distance_from_mean * 10000,
                    'distance_from_threshold_bps': distance_from_threshold * 10000,
                    'floor_bps': floor_bps,
                    'floor_check': f'{distance_from_mean * 10000:.2f} bps vs {floor_bps} bps floor',
                    'uniswap_price': current_uniswap_price,
                    'lido_price': current_lido_price,
                    'placed': False,
                    'filter_reason': ''
                }

                if distance_from_mean >= floor_ratio:
                    signal_entry['placed'] = True
                    position = 'short'
                    entry_time = current_time
                    entry_signal = current_signal
                    entry_uniswap_price = current_uniswap_price
                    entry_lido_price = current_lido_price
                    entry_signal_percentile = row.get('signal_percentile', np.nan)
                    entry_bps_diff = distance_from_mean * 10000
                    entry_volatility = row.get('volatility', np.nan)
                    entry_mu = mu
                else:
                    signal_entry['filter_reason'] = f'below floor: {distance_from_mean * 10000:.2f} < {floor_bps} bps'

                signals.append(signal_entry)

        else:
            # Exit signals - revert to mean
            should_exit = False
            price_return = 0

            if position == 'long' and current_signal <= mu:
                should_exit = True
                # For long: we bought wstETH when ratio was high (wstETH cheap)
                # P&L is based on uniswap price change
                if entry_uniswap_price and entry_uniswap_price != 0:
                    price_return = (current_uniswap_price - entry_uniswap_price) / entry_uniswap_price
                else:
                    price_return = 0

            elif position == 'short' and current_signal >= mu:
                should_exit = True
                # For short: we sold wstETH when ratio was low (wstETH expensive)
                if entry_uniswap_price and entry_uniswap_price != 0:
                    price_return = (entry_uniswap_price - current_uniswap_price) / entry_uniswap_price
                else:
                    price_return = 0

            if should_exit:
                exit_time = current_time
                holding_minutes = (exit_time - entry_time).total_seconds() / 60.0

                # Compute exit signal percentile and bps diff
                exit_signal_percentile = row.get('signal_percentile', np.nan)
                exit_bps_diff = abs(current_signal - mu) / mu * 10000 if mu != 0 else 0
                exit_volatility = row.get('volatility', np.nan)

                trade = {
                    'buy_time': entry_time,
                    'sell_time': exit_time,
                    'holding_period_minutes': holding_minutes,
                    'holding_period_hours': holding_minutes / 60.0,
                    'trade_type': position,
                    # Signal/ratio data
                    'entry_ratio': entry_signal,
                    'exit_ratio': current_signal,
                    'ratio_change': current_signal - entry_signal,
                    'ratio_change_bps': (current_signal - entry_signal) * 10000,
                    # Percentiles
                    'entry_signal_percentile': entry_signal_percentile,
                    'exit_signal_percentile': exit_signal_percentile,
                    # BPS diff from mean
                    'entry_bps_diff': entry_bps_diff,
                    'exit_bps_diff': exit_bps_diff,
                    # Actual realized return in bps
                    'realized_bps_return': price_return * 10000,
                    # Volatility at entry and exit
                    'entry_volatility': entry_volatility,
                    'exit_volatility': exit_volatility,
                    # Mean at entry and exit
                    'entry_mean': entry_mu,
                    'exit_mean': mu,
                    # Price data
                    'entry_uniswap_price': entry_uniswap_price,
                    'exit_uniswap_price': current_uniswap_price,
                    'price_change': current_uniswap_price - entry_uniswap_price,
                    'price_change_pct': ((current_uniswap_price - entry_uniswap_price) / entry_uniswap_price * 100) if entry_uniswap_price else 0,
                    'entry_lido_price': entry_lido_price,
                    'exit_lido_price': current_lido_price,
                    'trade_percentage_return': price_return * 100,
                    'trade_result': 'WIN' if price_return > 0 else 'LOSS',
                    # Parameters
                    'horizon_days': horizon_days,
                    'upper_pct': upper_pct,
                    'lower_pct': lower_pct,
                    'floor_bps': floor_bps
                }
                trades.append(trade)
                position = None

    return trades, signals, df


def analyze_signal_periods(df, upper_pct_col='upper_pct', lower_pct_col='lower_pct'):
    """
    Analyze periods when the signal is "inside" or "outside" a signal threshold.

    "Inside signal" = when signal > upper_pct (long signal) OR signal < lower_pct (short signal)
    "Outside signal" = when signal is between lower_pct and upper_pct (no signal)

    For each period range, computes:
    - num_periods: number of periods in the signal state
    - entry_bps_diff: bps diff from mean at entry (first period)
    - max_bps_diff, min_bps_diff, median_bps_diff: during the period
    - entry_percentile, max_percentile, min_percentile, median_percentile: signal percentiles
    - entry_volatility: volatility at start of period

    Returns:
        inside_periods: List of dicts for "inside signal" periods
        outside_periods: List of dicts for "outside signal" periods
    """
    inside_periods = []
    outside_periods = []

    # Track current state
    current_state = None  # 'long', 'short', or 'outside'
    period_start = None
    period_data = []

    for i, (current_time, row) in enumerate(df.iterrows()):
        signal = row['signal']
        upper_threshold = row[upper_pct_col]
        lower_threshold = row[lower_pct_col]
        mu = row['mu']
        bps_diff = row.get('bps_diff_from_mean', np.nan)
        signal_percentile = row.get('signal_percentile', np.nan)
        volatility = row.get('volatility', np.nan)
        volatility_1y = row.get('volatility_1y', np.nan)
        volatility_1y_percentile = row.get('volatility_1y_percentile', np.nan)

        # Skip if thresholds not available
        if pd.isna(upper_threshold) or pd.isna(lower_threshold) or pd.isna(signal):
            continue

        # Determine current signal state
        if signal > upper_threshold:
            new_state = 'long'
        elif signal < lower_threshold:
            new_state = 'short'
        else:
            new_state = 'outside'

        # Check for state transition
        if current_state is None:
            # First valid period
            current_state = new_state
            period_start = current_time
            period_data = [{
                'time': current_time,
                'bps_diff': bps_diff,
                'percentile': signal_percentile,
                'volatility': volatility,
                'volatility_1y': volatility_1y,
                'volatility_1y_percentile': volatility_1y_percentile,
                'signal': signal,
                'mu': mu
            }]
        elif new_state != current_state:
            # State transition - save the previous period
            if period_data:
                period_record = _compute_period_stats(
                    period_start,
                    period_data[-1]['time'],
                    current_state,
                    period_data
                )

                if current_state in ['long', 'short']:
                    inside_periods.append(period_record)
                else:
                    outside_periods.append(period_record)

            # Start new period
            current_state = new_state
            period_start = current_time
            period_data = [{
                'time': current_time,
                'bps_diff': bps_diff,
                'percentile': signal_percentile,
                'volatility': volatility,
                'volatility_1y': volatility_1y,
                'volatility_1y_percentile': volatility_1y_percentile,
                'signal': signal,
                'mu': mu
            }]
        else:
            # Same state - accumulate data
            period_data.append({
                'time': current_time,
                'bps_diff': bps_diff,
                'percentile': signal_percentile,
                'volatility': volatility,
                'volatility_1y': volatility_1y,
                'volatility_1y_percentile': volatility_1y_percentile,
                'signal': signal,
                'mu': mu
            })

    # Don't forget the last period
    if period_data:
        period_record = _compute_period_stats(
            period_start,
            period_data[-1]['time'],
            current_state,
            period_data
        )
        if current_state in ['long', 'short']:
            inside_periods.append(period_record)
        else:
            outside_periods.append(period_record)

    return inside_periods, outside_periods


def _compute_period_stats(start_time, end_time, signal_type, period_data):
    """Compute statistics for a signal period.

    For percentiles: we report the percentile AT THE SAME PERIOD as the max/min/median bps diff,
    not the max/min/median of percentile values themselves.
    """
    # Filter valid data points (non-NaN bps_diff)
    valid_data = [p for p in period_data if not pd.isna(p['bps_diff'])]

    if not valid_data:
        return {
            'start_time': start_time,
            'end_time': end_time,
            'duration_minutes': (end_time - start_time).total_seconds() / 60.0,
            'signal_type': signal_type,
            'num_periods': len(period_data),
            'entry_bps_diff': np.nan, 'max_bps_diff': np.nan, 'min_bps_diff': np.nan,
            'median_bps_diff': np.nan, 'mean_bps_diff': np.nan,
            'entry_percentile': np.nan, 'max_bps_percentile': np.nan,
            'min_bps_percentile': np.nan, 'median_bps_percentile': np.nan,
            'entry_volatility': np.nan, 'exit_volatility': np.nan,
            'entry_volatility_1y': np.nan, 'entry_volatility_1y_percentile': np.nan,
            'entry_signal': np.nan, 'exit_signal': np.nan,
            'entry_mean': np.nan, 'exit_mean': np.nan,
        }

    bps_diffs = [p['bps_diff'] for p in valid_data]

    # Find indices for max, min, and median bps_diff
    max_idx = np.argmax(bps_diffs)
    min_idx = np.argmin(bps_diffs)

    # For median, find the period closest to median value
    median_bps = np.median(bps_diffs)
    median_idx = np.argmin([abs(b - median_bps) for b in bps_diffs])

    record = {
        'start_time': start_time,
        'end_time': end_time,
        'duration_minutes': (end_time - start_time).total_seconds() / 60.0,
        'signal_type': signal_type,
        'num_periods': len(period_data),
        # BPS diff stats
        'entry_bps_diff': period_data[0]['bps_diff'] if period_data else np.nan,
        'max_bps_diff': valid_data[max_idx]['bps_diff'],
        'min_bps_diff': valid_data[min_idx]['bps_diff'],
        'median_bps_diff': median_bps,
        'mean_bps_diff': np.mean(bps_diffs),
        # Percentile at the SAME PERIOD as the corresponding bps_diff
        'entry_percentile': period_data[0]['percentile'] if period_data else np.nan,
        'max_bps_percentile': valid_data[max_idx]['percentile'],  # percentile when bps was at max
        'min_bps_percentile': valid_data[min_idx]['percentile'],  # percentile when bps was at min
        'median_bps_percentile': valid_data[median_idx]['percentile'],  # percentile when bps was at median
        # Volatility at entry (horizon-based)
        'entry_volatility': period_data[0]['volatility'] if period_data else np.nan,
        'exit_volatility': period_data[-1]['volatility'] if period_data else np.nan,
        # 1-year volatility at entry
        'entry_volatility_1y': period_data[0].get('volatility_1y', np.nan) if period_data else np.nan,
        'entry_volatility_1y_percentile': period_data[0].get('volatility_1y_percentile', np.nan) if period_data else np.nan,
        # Entry/exit signal values
        'entry_signal': period_data[0]['signal'] if period_data else np.nan,
        'exit_signal': period_data[-1]['signal'] if period_data else np.nan,
        'entry_mean': period_data[0]['mu'] if period_data else np.nan,
        'exit_mean': period_data[-1]['mu'] if period_data else np.nan,
    }
    return record


def compute_monthly_apy(trades):
    """
    Compute APY for each calendar month based on trades.

    Returns:
        Dict mapping (year, month) to APY and trade statistics
    """
    monthly_stats = defaultdict(lambda: {'trades': [], 'returns': []})

    for trade in trades:
        sell_time = trade['sell_time']
        year_month = (sell_time.year, sell_time.month)
        monthly_stats[year_month]['trades'].append(trade)
        monthly_stats[year_month]['returns'].append(trade['trade_percentage_return'])

    monthly_apy = {}
    for year_month, data in monthly_stats.items():
        returns = [r for r in data['returns'] if not np.isnan(r)]  # Filter out NaN returns
        num_trades = len(returns)
        trades_list = [t for t in data['trades'] if not np.isnan(t['trade_percentage_return'])]

        if num_trades > 0:
            avg_return_pct = np.nanmean(returns)
            total_return_pct = np.nansum(returns)
            # Annualize: assume we could do this many trades per month * 12
            trades_per_month = num_trades
            annualized_return = avg_return_pct * trades_per_month * 12

            # Count wins/losses
            wins = sum(1 for r in returns if r > 0)
            losses = sum(1 for r in returns if r <= 0)

            # Long vs short breakdown
            long_trades = [t for t in trades_list if t['trade_type'] == 'long']
            short_trades = [t for t in trades_list if t['trade_type'] == 'short']

            long_returns = [t['trade_percentage_return'] for t in long_trades if not np.isnan(t['trade_percentage_return'])]
            short_returns = [t['trade_percentage_return'] for t in short_trades if not np.isnan(t['trade_percentage_return'])]

            monthly_apy[year_month] = {
                'year': year_month[0],
                'month': year_month[1],
                'num_trades': num_trades,
                'num_long': len(long_trades),
                'num_short': len(short_trades),
                'wins': wins,
                'losses': losses,
                'hit_rate_pct': (wins / num_trades * 100) if num_trades > 0 else 0,
                'avg_return_pct': avg_return_pct,
                'total_return_pct': total_return_pct,
                'max_return_pct': max(returns) if returns else 0,
                'min_return_pct': min(returns) if returns else 0,
                'annualized_return_pct': annualized_return,
                'avg_holding_minutes': np.nanmean([t['holding_period_minutes'] for t in trades_list]) if trades_list else 0,
                'avg_holding_hours': np.nanmean([t['holding_period_hours'] for t in trades_list]) if trades_list else 0,
                'long_return_pct': np.nanmean(long_returns) if long_returns else 0,
                'short_return_pct': np.nanmean(short_returns) if short_returns else 0,
            }

    return monthly_apy


def print_detailed_summary(trades, signals, monthly_apy, horizon_days, upper_pct, lower_pct, floor_bps):
    """Print detailed summary of simulation results."""
    print("\n" + "="*80)
    print(f"DETAILED SIMULATION SUMMARY")
    print(f"Parameters: horizon={horizon_days}d, percentiles={upper_pct}/{lower_pct}, floor={floor_bps}bps")
    print("="*80)

    # Signal summary
    total_signals = len(signals)
    placed_signals = sum(1 for s in signals if s['placed'])
    filtered_signals = total_signals - placed_signals
    long_signals = sum(1 for s in signals if s['signal_type'] == 'long')
    short_signals = sum(1 for s in signals if s['signal_type'] == 'short')

    print(f"\n--- SIGNAL SUMMARY ---")
    print(f"Total signals triggered: {total_signals}")
    print(f"  - Long signals: {long_signals}")
    print(f"  - Short signals: {short_signals}")
    print(f"Signals placed (passed floor): {placed_signals} ({placed_signals/total_signals*100:.1f}%)" if total_signals > 0 else "No signals")
    print(f"Signals filtered (below floor): {filtered_signals} ({filtered_signals/total_signals*100:.1f}%)" if total_signals > 0 else "")

    # Trade summary
    if trades:
        # Filter out trades with NaN returns
        valid_trades = [t for t in trades if not np.isnan(t['trade_percentage_return'])]

        print(f"\n--- TRADE SUMMARY ---")
        print(f"Total trades executed: {len(trades)} ({len(trades) - len(valid_trades)} with invalid data)")
        long_trades = [t for t in valid_trades if t['trade_type'] == 'long']
        short_trades = [t for t in valid_trades if t['trade_type'] == 'short']
        print(f"  - Long trades: {len(long_trades)}")
        print(f"  - Short trades: {len(short_trades)}")

        wins = sum(1 for t in valid_trades if t['trade_percentage_return'] > 0)
        losses = len(valid_trades) - wins
        print(f"Wins: {wins}, Losses: {losses}, Hit Rate: {wins/len(valid_trades)*100:.1f}%" if valid_trades else "No valid trades")

        if valid_trades:
            avg_return = np.nanmean([t['trade_percentage_return'] for t in valid_trades])
            total_return = np.nansum([t['trade_percentage_return'] for t in valid_trades])
            print(f"Avg return per trade: {avg_return:.4f}%")
            print(f"Total cumulative return: {total_return:.4f}%")

            avg_holding = np.nanmean([t['holding_period_hours'] for t in valid_trades])
            print(f"Avg holding period: {avg_holding:.1f} hours")

    # Monthly breakdown
    if monthly_apy:
        print(f"\n--- MONTHLY BREAKDOWN ---")
        print(f"{'Year-Month':<12} {'Trades':>7} {'Long':>5} {'Short':>6} {'Wins':>5} {'Hit%':>6} {'Avg Ret%':>9} {'Total Ret%':>11} {'Ann Ret%':>10}")
        print("-" * 85)

        sorted_months = sorted(monthly_apy.keys())
        for ym in sorted_months:
            m = monthly_apy[ym]
            print(f"{m['year']}-{m['month']:02d}      {m['num_trades']:>7} {m['num_long']:>5} {m['num_short']:>6} {m['wins']:>5} {m['hit_rate_pct']:>5.1f}% {m['avg_return_pct']:>8.4f}% {m['total_return_pct']:>10.4f}% {m['annualized_return_pct']:>9.2f}%")

        # Totals
        total_trades = sum(m['num_trades'] for m in monthly_apy.values())
        total_wins = sum(m['wins'] for m in monthly_apy.values())
        total_ret = sum(m['total_return_pct'] for m in monthly_apy.values())
        avg_ann_ret = np.mean([m['annualized_return_pct'] for m in monthly_apy.values()])
        print("-" * 85)
        print(f"{'TOTAL':<12} {total_trades:>7} {'-':>5} {'-':>6} {total_wins:>5} {total_wins/total_trades*100 if total_trades else 0:>5.1f}% {'-':>9} {total_ret:>10.4f}% {avg_ann_ret:>9.2f}%")

    print("\n" + "="*80)


def run_simulation(input_file, horizon_days, upper_pct, lower_pct, floor_bps, output_dir=".", verbose=True, start_date=None):
    """
    Run a single simulation with the given parameters over all available data.

    Args:
        input_file: Path to minute-level CSV file
        horizon_days: Historical lookback period in days (7, 14, or 30)
        upper_pct: Upper percentile threshold (e.g., 90, 95, 98)
        lower_pct: Lower percentile threshold (e.g., 10, 5, 2)
        floor_bps: Minimum distance from mean in bps (10, 15, 20)
        output_dir: Output directory for results
        verbose: Print detailed output
        start_date: Optional start date to filter data (format: YYYY-MM-DD)

    Returns:
        trades: List of executed trades
        signals: List of all signals
        monthly_apy: Monthly APY statistics
        stats: Overall statistics
    """
    # Load data
    df = load_data(input_file, start_date)
    print(f"Loaded {len(df)} records from {df.index.min()} to {df.index.max()}")

    # Compute rolling percentiles with outlier removal
    df = compute_rolling_percentiles_with_outlier_removal(df, horizon_days, upper_pct, lower_pct)

    # Run simulation
    trades, signals, trading_data = simulate_trades(df, horizon_days, upper_pct, lower_pct, floor_bps)

    # Compute statistics
    trading_period_minutes = (df.index.max() - df.index.min()).total_seconds() / 60.0
    stats = print_trade_statistics(
        [{'trade percentage return': t['trade_percentage_return'], 'holding period': t['holding_period_minutes']}
         for t in trades],
        trading_period_minutes
    )

    # Compute monthly APY
    monthly_apy = compute_monthly_apy(trades)

    # Print detailed summary
    if verbose:
        print_detailed_summary(trades, signals, monthly_apy, horizon_days, upper_pct, lower_pct, floor_bps)

    # Prepare output file names
    base_name = f"simulation_horizon{horizon_days}_upper{upper_pct}_lower{lower_pct}_floor{floor_bps}"
    trades_file = os.path.join(output_dir, base_name + "_trades.csv")
    signals_file = os.path.join(output_dir, base_name + "_signals.csv")
    monthly_file = os.path.join(output_dir, base_name + "_monthly.csv")
    pdf_file = os.path.join(output_dir, base_name + ".pdf")

    # Save trades
    if trades:
        trades_df = pd.DataFrame(trades)
        trades_df.to_csv(trades_file, index=False)
        print(f"\nSaved {len(trades)} trades to {trades_file}")

        # Append statistics
        with open(trades_file, 'a') as f:
            f.write("\n\n# Summary Statistics\n")
            for key, value in stats.items():
                f.write(f"# {key}: {value}\n")
    else:
        print(f"\nNo trades to save")

    # Save signals
    if signals:
        signals_df = pd.DataFrame(signals)
        signals_df.to_csv(signals_file, index=False)
        placed_count = sum(1 for s in signals if s['placed'])
        print(f"Saved {len(signals)} signals ({placed_count} placed, {len(signals) - placed_count} filtered) to {signals_file}")

    # Save monthly APY
    if monthly_apy:
        monthly_df = pd.DataFrame(list(monthly_apy.values()))
        monthly_df.sort_values(['year', 'month'], inplace=True)
        monthly_df.to_csv(monthly_file, index=False)
        print(f"Saved monthly APY to {monthly_file}")

    # Analyze signal periods (inside/outside signal ranges)
    inside_periods, outside_periods = analyze_signal_periods(trading_data)

    # Save signal period analysis
    inside_file = os.path.join(output_dir, base_name + "_inside_signal_periods.csv")
    outside_file = os.path.join(output_dir, base_name + "_outside_signal_periods.csv")

    if inside_periods:
        inside_df = pd.DataFrame(inside_periods)
        inside_df.to_csv(inside_file, index=False)
        print(f"Saved {len(inside_periods)} 'inside signal' periods to {inside_file}")

    if outside_periods:
        outside_df = pd.DataFrame(outside_periods)
        outside_df.to_csv(outside_file, index=False)
        print(f"Saved {len(outside_periods)} 'outside signal' periods to {outside_file}")

    # Create plot
    class Args:
        pass
    args = Args()
    args.A, args.B, args.C, args.D, args.E = horizon_days, upper_pct, lower_pct, 0, 0
    args.strategy = f"percentile_{upper_pct}/{lower_pct}_floor{floor_bps}"

    # Convert trades to format expected by plot function
    plot_trades = []
    for t in trades:
        plot_trades.append({
            'buy time': t['buy_time'],
            'sell time': t['sell_time'],
            'buy ratio': t['entry_ratio'],
            'sell ratio': t['exit_ratio'],
            'trade percentage return': t['trade_percentage_return'],
            'holding period': t['holding_period_minutes']
        })

    plot_trading_signals(
        trading_data, plot_trades, pdf_file, args, stats,
        price_column='signal', y_label='Ratio (lido_price/uniswap_price)',
        buy_price_key='buy ratio', sell_price_key='sell ratio'
    )
    print(f"Saved plot to {pdf_file}")

    return trades, signals, monthly_apy, stats


def run_full_simulation(input_file, output_dir=".", start_date=None):
    """
    Run simulation over all parameter combinations:
    - horizon_days (time horizon): 7, 14, 30 days
    - upper_pct/lower_pct (percentile pairs): 90/10, 95/5, 98/2
    - floor_bps: 10, 15, 20

    Returns aggregated results.
    """
    horizon_values = [7, 14, 30]
    percentile_pairs = [(90, 10), (95, 5), (98, 2)]
    floor_values = [10, 15, 20]

    all_results = []
    all_monthly = []

    for horizon_days in horizon_values:
        for upper_pct, lower_pct in percentile_pairs:
            for floor_bps in floor_values:
                print(f"\n{'='*80}")
                print(f"Running: horizon={horizon_days}d, percentiles={upper_pct}/{lower_pct}, floor={floor_bps}bps")
                print('='*80)

                trades, signals, monthly_apy, stats = run_simulation(
                    input_file, horizon_days, upper_pct, lower_pct, floor_bps, output_dir, verbose=True, start_date=start_date
                )

                result = {
                    'horizon_days': horizon_days,
                    'upper_pct': upper_pct,
                    'lower_pct': lower_pct,
                    'floor_bps': floor_bps,
                    'total_signals': len(signals),
                    'placed_trades': len(trades),
                    'filtered_signals': len(signals) - len(trades),
                    **stats
                }
                all_results.append(result)

                # Collect monthly data with parameters
                for ym, m in monthly_apy.items():
                    m_copy = m.copy()
                    m_copy['horizon_days'] = horizon_days
                    m_copy['upper_pct'] = upper_pct
                    m_copy['lower_pct'] = lower_pct
                    m_copy['floor_bps'] = floor_bps
                    all_monthly.append(m_copy)

    # Save summary
    summary_df = pd.DataFrame(all_results)
    summary_file = os.path.join(output_dir, "simulation_summary.csv")
    summary_df.to_csv(summary_file, index=False)
    print(f"\nSaved summary to {summary_file}")

    # Save consolidated monthly data
    if all_monthly:
        monthly_df = pd.DataFrame(all_monthly)
        monthly_df.sort_values(['horizon_days', 'upper_pct', 'lower_pct', 'floor_bps', 'year', 'month'], inplace=True)
        monthly_file = os.path.join(output_dir, "monthly_summary_all.csv")
        monthly_df.to_csv(monthly_file, index=False)
        print(f"Saved consolidated monthly data to {monthly_file}")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="wstETH/ETH Mean Reversion Trading Strategy Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run single simulation
  python mean_reversion.py --input data.csv --horizon 7 --upper_pct 95 --lower_pct 5 --floor_bps 10

  # Run with specific percentile pair
  python mean_reversion.py --input data.csv --horizon 14 --upper_pct 98 --lower_pct 2 --floor_bps 15

  # Run all parameter combinations
  python mean_reversion.py --input data.csv --run_all

  # Filter early data with quality issues
  python mean_reversion.py --input data.csv --run_all --start_date 2023-06-01
        """
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Path to minute-level CSV file with wstETH/ETH data")
    parser.add_argument("--horizon", type=int, default=7,
                        help="Historical lookback period in days for percentile calculation (7, 14, or 30)")
    parser.add_argument("--upper_pct", type=int, default=95,
                        help="Upper percentile threshold (e.g., 90, 95, 98)")
    parser.add_argument("--lower_pct", type=int, default=5,
                        help="Lower percentile threshold (e.g., 10, 5, 2)")
    parser.add_argument("--floor_bps", type=int, default=10,
                        help="Minimum distance from mean in basis points to place trade (10, 15, or 20)")
    parser.add_argument("--output_dir", type=str, default=".",
                        help="Output directory for results")
    parser.add_argument("--start_date", type=str, default=None,
                        help="Start date for simulation (format: YYYY-MM-DD). Use to filter early data with quality issues.")
    parser.add_argument("--run_all", action="store_true",
                        help="Run all parameter combinations (overrides individual params)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.run_all:
        run_full_simulation(args.input, args.output_dir, args.start_date)
    else:
        run_simulation(args.input, args.horizon, args.upper_pct, args.lower_pct, args.floor_bps, args.output_dir, start_date=args.start_date)
