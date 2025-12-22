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


def load_data(file_path):
    """
    Load minute-level CSV and prepare for simulation.
    """
    df = pd.read_csv(file_path)
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    df.sort_values('datetime', inplace=True)
    df.set_index('datetime', inplace=True)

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
        DataFrame with added columns: mu, sigma, upper_pct, lower_pct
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

        # Entry signals
        if position is None:
            # Check for long signal (ratio above upper percentile)
            if current_signal > upper_threshold:
                distance_from_mean = abs(current_signal - mu) / mu
                signal_entry = {
                    'time': current_time,
                    'signal_type': 'long',
                    'ratio': current_signal,
                    'threshold': upper_threshold,
                    'mean': mu,
                    'distance_from_mean_bps': distance_from_mean * 10000,
                    'floor_bps': floor_bps,
                    'uniswap_price': current_uniswap_price,
                    'lido_price': current_lido_price,
                    'placed': False
                }

                if distance_from_mean >= floor_ratio:
                    signal_entry['placed'] = True
                    position = 'long'
                    entry_time = current_time
                    entry_signal = current_signal
                    entry_uniswap_price = current_uniswap_price
                    entry_lido_price = current_lido_price

                signals.append(signal_entry)

            # Check for short signal (ratio below lower percentile)
            elif current_signal < lower_threshold:
                distance_from_mean = abs(current_signal - mu) / mu
                signal_entry = {
                    'time': current_time,
                    'signal_type': 'short',
                    'ratio': current_signal,
                    'threshold': lower_threshold,
                    'mean': mu,
                    'distance_from_mean_bps': distance_from_mean * 10000,
                    'floor_bps': floor_bps,
                    'uniswap_price': current_uniswap_price,
                    'lido_price': current_lido_price,
                    'placed': False
                }

                if distance_from_mean >= floor_ratio:
                    signal_entry['placed'] = True
                    position = 'short'
                    entry_time = current_time
                    entry_signal = current_signal
                    entry_uniswap_price = current_uniswap_price
                    entry_lido_price = current_lido_price

                signals.append(signal_entry)

        else:
            # Exit signals - revert to mean
            should_exit = False

            if position == 'long' and current_signal <= mu:
                should_exit = True
                # For long: we bought wstETH when ratio was high (wstETH cheap)
                # P&L is based on uniswap price change
                # When ratio > 1, wstETH is trading below lido value
                # We profit when uniswap price increases relative to entry
                price_return = (current_uniswap_price - entry_uniswap_price) / entry_uniswap_price

            elif position == 'short' and current_signal >= mu:
                should_exit = True
                # For short: we sold wstETH when ratio was low (wstETH expensive)
                # We profit when uniswap price decreases relative to entry
                price_return = (entry_uniswap_price - current_uniswap_price) / entry_uniswap_price

            if should_exit:
                exit_time = current_time
                holding_minutes = (exit_time - entry_time).total_seconds() / 60.0

                trade = {
                    'buy_time': entry_time,
                    'sell_time': exit_time,
                    'holding_period': holding_minutes,
                    'trade_type': position,
                    'entry_ratio': entry_signal,
                    'exit_ratio': current_signal,
                    'entry_uniswap_price': entry_uniswap_price,
                    'exit_uniswap_price': current_uniswap_price,
                    'entry_lido_price': entry_lido_price,
                    'exit_lido_price': current_lido_price,
                    'trade_percentage_return': price_return * 100,
                    'horizon_days': horizon_days,
                    'upper_pct': upper_pct,
                    'lower_pct': lower_pct,
                    'floor_bps': floor_bps
                }
                trades.append(trade)
                position = None

    return trades, signals, df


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
        returns = data['returns']
        num_trades = len(returns)

        if num_trades > 0:
            avg_return_pct = np.mean(returns)
            # Annualize: assume we could do this many trades per month * 12
            trades_per_month = num_trades
            annualized_return = avg_return_pct * trades_per_month * 12

            monthly_apy[year_month] = {
                'year': year_month[0],
                'month': year_month[1],
                'num_trades': num_trades,
                'avg_return_pct': avg_return_pct,
                'total_return_pct': sum(returns),
                'annualized_return_pct': annualized_return,
                'hit_rate': np.mean([1 if r > 0 else 0 for r in returns]) * 100,
                'avg_holding_minutes': np.mean([t['holding_period'] for t in data['trades']])
            }

    return monthly_apy


def run_simulation(input_file, horizon_days, upper_pct, lower_pct, floor_bps, output_dir="."):
    """
    Run a single simulation with the given parameters over all available data.

    Args:
        input_file: Path to minute-level CSV file
        horizon_days: Historical lookback period in days (7, 14, or 30)
        upper_pct: Upper percentile threshold (e.g., 90, 95, 98)
        lower_pct: Lower percentile threshold (e.g., 10, 5, 2)
        floor_bps: Minimum distance from mean in bps (10, 15, 20)
        output_dir: Output directory for results

    Returns:
        trades: List of executed trades
        signals: List of all signals
        monthly_apy: Monthly APY statistics
        stats: Overall statistics
    """
    # Load data
    df = load_data(input_file)
    print(f"Loaded {len(df)} records from {df.index.min()} to {df.index.max()}")

    # Compute rolling percentiles with outlier removal
    df = compute_rolling_percentiles_with_outlier_removal(df, horizon_days, upper_pct, lower_pct)

    # Run simulation
    trades, signals, trading_data = simulate_trades(df, horizon_days, upper_pct, lower_pct, floor_bps)

    # Compute statistics
    trading_period_minutes = (df.index.max() - df.index.min()).total_seconds() / 60.0
    stats = print_trade_statistics(
        [{'trade percentage return': t['trade_percentage_return'], 'holding period': t['holding_period']}
         for t in trades],
        trading_period_minutes
    )

    # Compute monthly APY
    monthly_apy = compute_monthly_apy(trades)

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
        print(f"Saved {len(trades)} trades to {trades_file}")

        # Append statistics
        with open(trades_file, 'a') as f:
            f.write("\n\n")
            for key, value in stats.items():
                f.write(f"{key},{value}\n")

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
            'holding period': t['holding_period']
        })

    plot_trading_signals(
        trading_data, plot_trades, pdf_file, args, stats,
        price_column='signal', y_label='Ratio (lido_price/uniswap_price)',
        buy_price_key='buy ratio', sell_price_key='sell ratio'
    )
    print(f"Saved plot to {pdf_file}")

    return trades, signals, monthly_apy, stats


def run_full_simulation(input_file, output_dir="."):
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

    for horizon_days in horizon_values:
        for upper_pct, lower_pct in percentile_pairs:
            for floor_bps in floor_values:
                print(f"\n{'='*60}")
                print(f"Running: horizon={horizon_days}d, percentiles={upper_pct}/{lower_pct}, floor={floor_bps}bps")
                print('='*60)

                trades, signals, monthly_apy, stats = run_simulation(
                    input_file, horizon_days, upper_pct, lower_pct, floor_bps, output_dir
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

    # Save summary
    summary_df = pd.DataFrame(all_results)
    summary_file = os.path.join(output_dir, "simulation_summary.csv")
    summary_df.to_csv(summary_file, index=False)
    print(f"\nSaved summary to {summary_file}")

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
    parser.add_argument("--run_all", action="store_true",
                        help="Run all parameter combinations (overrides individual params)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.run_all:
        run_full_simulation(args.input, args.output_dir)
    else:
        run_simulation(args.input, args.horizon, args.upper_pct, args.lower_pct, args.floor_bps, args.output_dir)
