#!/usr/bin/env python3
"""
Mean reversion trading strategy.
Supports both ratio-based (e.g., wstETH/ETH with Lido) and price-based (e.g., USDC/USDT) trading.
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from scipy.stats import norm

from utils import print_trade_statistics, plot_trading_signals, save_trades_with_stats


def load_data(file_path, mode="ratio"):
    """
    Load minute-level CSV and prepare for simulation.

    Args:
        file_path: Path to CSV file
        mode: "ratio" (uses lido_price/uniswap_price) or "price" (uses uniswap_price directly)
    """
    df = pd.read_csv(file_path)
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    df.sort_values('datetime', inplace=True)
    df.set_index('datetime', inplace=True)

    if mode == "ratio":
        df['signal'] = df['lido_price'] / df['uniswap_price']
    else:  # price mode
        df['signal'] = df['uniswap_price']

    return df


def simulate_trades(df, trading_start, trading_end, A, B, C, strategy, mode="ratio"):
    """
    Simulate trades over the trading period using the specified strategy.

    Args:
        df: DataFrame with 'signal' column (ratio or price)
        trading_start, trading_end: Trading period boundaries
        A: Historical period in days for rolling statistics
        B: Upper percentile threshold
        C: Lower percentile threshold
        strategy: "mean", "wsteth", "both", or "percentile"
        mode: "ratio" or "price"
    """
    df = df.copy()

    # Compute rolling statistics
    df['mu'] = df['signal'].rolling(f"{A}D").mean()
    df['sigma'] = df['signal'].rolling(f"{A}D").std()

    # Pre-compute rolling percentiles for percentile strategy
    if strategy == "percentile":
        df['upper_pct'] = df['signal'].rolling(f"{A}D").quantile(B / 100.0)
        df['lower_pct'] = df['signal'].rolling(f"{A}D").quantile(C / 100.0)

    trading_data = df.loc[trading_start:trading_end].copy()
    trades = []
    position = None
    entry_time = None
    entry_signal = None
    entry_uniswap_price = None
    entry_lido_price = None

    for current_time, row in trading_data.iterrows():
        mu = row['mu']
        sigma = row['sigma']
        if pd.isna(mu) or pd.isna(sigma) or sigma == 0:
            continue

        # Compute thresholds
        if strategy == "percentile":
            if pd.isna(row['upper_pct']) or pd.isna(row['lower_pct']):
                continue
            threshold_high = row['upper_pct']
            threshold_low = row['lower_pct']
        else:
            threshold_high = norm.ppf(B / 100.0, loc=mu, scale=sigma)
            threshold_low = norm.ppf(C / 100.0, loc=mu, scale=sigma)

        current_signal = row['signal']

        # Entry signals
        if position is None:
            if strategy in ["mean", "both", "percentile"]:
                if current_signal > threshold_high:
                    position = 'long'
                    entry_time = current_time
                    entry_signal = current_signal
                    entry_uniswap_price = row.get('uniswap_price')
                    entry_lido_price = row.get('lido_price')
                elif current_signal < threshold_low:
                    position = 'short'
                    entry_time = current_time
                    entry_signal = current_signal
                    entry_uniswap_price = row.get('uniswap_price')
                    entry_lido_price = row.get('lido_price')
            elif strategy == "wsteth":
                if current_signal > threshold_high:
                    position = 'long'
                    entry_time = current_time
                    entry_signal = current_signal
                    entry_uniswap_price = row.get('uniswap_price')
                    entry_lido_price = row.get('lido_price')
        else:
            # Exit signals
            should_exit = False
            exit_signal = current_signal

            if strategy in ["mean", "percentile"]:
                if position == 'long' and current_signal <= mu:
                    should_exit = True
                    ret = (entry_signal - exit_signal) / entry_signal
                elif position == 'short' and current_signal >= mu:
                    should_exit = True
                    ret = (exit_signal - entry_signal) / entry_signal
            elif strategy == "wsteth":
                if position == 'long' and current_signal < threshold_low:
                    should_exit = True
                    ret = (entry_signal - exit_signal) / entry_signal
            elif strategy == "both":
                if position == 'long' and current_signal < threshold_low:
                    should_exit = True
                    ret = (entry_signal - exit_signal) / entry_signal
                elif position == 'short' and current_signal > threshold_high:
                    should_exit = True
                    ret = (exit_signal - entry_signal) / entry_signal

            if should_exit:
                exit_time = current_time
                holding = (exit_time - entry_time).total_seconds() / 60.0

                trade = {
                    'buy time': entry_time,
                    'sell time': exit_time,
                    'holding period': holding,
                    'trade percentage return': ret * 100,
                    'trade_type': position,
                    'strategy': strategy
                }

                # Add mode-specific fields
                if mode == "ratio":
                    trade.update({
                        'buy ratio': entry_signal,
                        'sell ratio': exit_signal,
                        'buy uniswap price': entry_uniswap_price,
                        'buy lido price': entry_lido_price,
                        'sell uniswap price': row.get('uniswap_price'),
                        'sell lido price': row.get('lido_price'),
                    })
                else:
                    trade.update({
                        'buy price': entry_signal,
                        'sell price': exit_signal,
                    })

                trades.append(trade)
                position = None

    return trades, trading_data


def run_simulation(input_file, mode, strategy, A, B, C, D, E, output_dir="."):
    """
    Run a single simulation with the given parameters.
    """
    import os

    df = load_data(input_file, mode)
    trading_end = pd.Timestamp.today() - pd.Timedelta(days=E)
    trading_start = trading_end - pd.Timedelta(days=D)
    df = df[(df.index >= trading_start - pd.Timedelta(days=A)) & (df.index <= trading_end)]

    trades, trading_data = simulate_trades(df, trading_start, trading_end, A, B, C, strategy, mode)

    base_name = f"trading_A{A}_B{B}_C{C}_D{D}_E{E}_{strategy}_{mode}"
    pdf_file = os.path.join(output_dir, base_name + ".pdf")
    csv_file = os.path.join(output_dir, base_name + ".csv")

    trades_df = pd.DataFrame(trades)
    trades_df.to_csv(csv_file, index=False)
    print("Trades dataset:")
    print(trades_df)

    trading_period_minutes = (trading_end - trading_start).total_seconds() / 60.0
    stats = print_trade_statistics(trades, trading_period_minutes)

    with open(csv_file, 'a') as f:
        f.write("\n\n")
        for key, value in stats.items():
            f.write(f"{key},{value}\n")

    # Plot configuration based on mode
    if mode == "ratio":
        price_col, y_label = 'signal', 'Ratio (lido_price/uniswap_price)'
        buy_key, sell_key = 'buy ratio', 'sell ratio'
    else:
        price_col, y_label = 'signal', 'Price'
        buy_key, sell_key = 'buy price', 'sell price'

    class Args:
        pass
    args = Args()
    args.A, args.B, args.C, args.D, args.E, args.strategy = A, B, C, D, E, strategy

    plot_trading_signals(trading_data, trades, pdf_file, args, stats,
                         price_column=price_col, y_label=y_label,
                         buy_price_key=buy_key, sell_price_key=sell_key)

    return trades, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trading Strategy Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ratio-based simulation (wstETH/ETH with Lido)
  python trading_strategy.py --mode ratio --input data.csv --strategy mean

  # Price-based simulation (single asset)
  python trading_strategy.py --mode price --input swaps.csv --strategy both
        """
    )
    parser.add_argument("--mode", type=str, choices=["ratio", "price"], required=True,
                        help="Trading mode: 'ratio' (lido/uniswap) or 'price' (uniswap only)")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to minute-level CSV file")
    parser.add_argument("--A", type=int, default=7,
                        help="Historical period in days for rolling statistics")
    parser.add_argument("--B", type=float, default=95,
                        help="Upper percentile threshold (e.g., 95)")
    parser.add_argument("--C", type=float, default=5,
                        help="Lower percentile threshold (e.g., 5)")
    parser.add_argument("--D", type=int, default=14,
                        help="Trading period in days")
    parser.add_argument("--E", type=int, default=0,
                        help="Offset days before today as simulation end date")
    parser.add_argument("--strategy", type=str, default="mean",
                        choices=["mean", "wsteth", "both", "percentile"],
                        help="Trading strategy")
    parser.add_argument("--output_dir", type=str, default=".",
                        help="Output directory for results")
    args = parser.parse_args()

    run_simulation(args.input, args.mode, args.strategy,
                   args.A, args.B, args.C, args.D, args.E, args.output_dir)
