#!/usr/bin/env python3
"""
Summarize TWAP Mean-Reversion Strategy Results.

Reads all trade and signal CSVs and produces a comparison summary.
Can filter by year.

Usage:
    python summarize_twap_strategies.py [--year 2025]
"""

import argparse
import os
import pandas as pd
import numpy as np
from glob import glob


def load_signal_counts(window, threshold, data_dir):
    """Load entry signals and count block signals from CSV."""
    entry_signals_file = os.path.join(data_dir, f'twap_{window}d_{threshold}bps_entry_signals.csv')

    n_entry_signals = 0
    n_block_signals = 0

    if os.path.exists(entry_signals_file):
        entry_df = pd.read_csv(entry_signals_file)
        n_entry_signals = len(entry_df)

    return n_entry_signals, n_block_signals


def analyze_strategies(data_dir, year_filter=None):
    """Analyze all TWAP strategy configurations."""

    configs = [
        (7, 5), (7, 10),
        (14, 5), (14, 10),
        (30, 5), (30, 10),
        (60, 5), (60, 10),
        (120, 5), (120, 10)
    ]

    results = []

    for window, threshold in configs:
        trades_file = os.path.join(data_dir, f'twap_{window}d_{threshold}bps_trades.csv')
        signals_file = os.path.join(data_dir, f'twap_{window}d_{threshold}bps_entry_signals.csv')

        if not os.path.exists(trades_file):
            print(f"Warning: {trades_file} not found, skipping")
            continue

        # Load trades
        trades_df = pd.read_csv(trades_file)
        trades_df['entry_datetime'] = pd.to_datetime(trades_df['entry_datetime'])

        # Load entry signals
        entry_signals_df = pd.DataFrame()
        if os.path.exists(signals_file):
            entry_signals_df = pd.read_csv(signals_file)
            entry_signals_df['entry_datetime'] = pd.to_datetime(entry_signals_df['entry_datetime'])

        # Apply year filter if specified
        if year_filter:
            trades_df = trades_df[trades_df['entry_datetime'].dt.year == year_filter]
            if len(entry_signals_df) > 0:
                entry_signals_df = entry_signals_df[entry_signals_df['entry_datetime'].dt.year == year_filter]

        # Calculate metrics
        n_trades = len(trades_df)
        n_entry_signals = len(entry_signals_df)

        # Estimate block signals from entry signals (rough approximation based on typical ratios)
        # This is a placeholder - actual block signals would need to be recalculated
        # For now, we'll load from the original run output if available
        n_block_signals = 0

        if n_trades > 0:
            avg_return = trades_df['bps_return'].mean()
            total_return = trades_df['bps_return'].sum()
            win_rate = (trades_df['bps_return'] > 0).mean() * 100
            avg_duration_hrs = trades_df['duration_seconds'].mean() / 3600
            annualized = total_return / 10000 * 100

            # Long/Short breakdown
            n_long = len(trades_df[trades_df['direction'] == 'long'])
            n_short = len(trades_df[trades_df['direction'] == 'short'])
        else:
            avg_return = 0
            total_return = 0
            win_rate = 0
            avg_duration_hrs = 0
            annualized = 0
            n_long = 0
            n_short = 0

        results.append({
            'Config': f'{window}d/{threshold}bps',
            'Window': window,
            'Threshold': threshold,
            'Entry Signals': n_entry_signals,
            'Trades': n_trades,
            'Long': n_long,
            'Short': n_short,
            'Avg Return (bps)': round(avg_return, 2),
            'Total Return (bps)': round(total_return, 0),
            'Win Rate (%)': round(win_rate, 1),
            'Avg Duration (hrs)': round(avg_duration_hrs, 1),
            'Annualized (%)': round(annualized, 2)
        })

    return pd.DataFrame(results)


def print_summary(df, year_filter=None):
    """Print formatted summary."""
    year_str = f" ({year_filter})" if year_filter else " (All Time)"

    print()
    print("=" * 120)
    print(f"TWAP Mean-Reversion Strategy Summary{year_str}")
    print("=" * 120)
    print()

    # Select columns for display
    display_cols = ['Config', 'Entry Signals', 'Trades', 'Long', 'Short',
                    'Avg Return (bps)', 'Total Return (bps)', 'Win Rate (%)',
                    'Avg Duration (hrs)', 'Annualized (%)']

    print(df[display_cols].to_string(index=False))

    print()
    print("=" * 120)
    print("RANKINGS")
    print("=" * 120)

    if len(df) > 0 and df['Trades'].sum() > 0:
        # Filter to configs with trades
        df_with_trades = df[df['Trades'] > 0]

        if len(df_with_trades) > 0:
            best_total = df_with_trades.loc[df_with_trades['Total Return (bps)'].idxmax()]
            best_avg = df_with_trades.loc[df_with_trades['Avg Return (bps)'].idxmax()]
            most_trades = df_with_trades.loc[df_with_trades['Trades'].idxmax()]
            best_win_rate = df_with_trades.loc[df_with_trades['Win Rate (%)'].idxmax()]

            print(f"\n1. HIGHEST TOTAL RETURN:    {best_total['Config']:>12} = {best_total['Total Return (bps)']:,.0f} bps ({best_total['Trades']} trades)")
            print(f"2. HIGHEST AVG RETURN:      {best_avg['Config']:>12} = {best_avg['Avg Return (bps)']:.2f} bps/trade")
            print(f"3. MOST OPPORTUNITIES:      {most_trades['Config']:>12} = {most_trades['Trades']} trades")
            print(f"4. HIGHEST WIN RATE:        {best_win_rate['Config']:>12} = {best_win_rate['Win Rate (%)']:.1f}%")

            # Best efficiency (return per hour)
            df_eff = df_with_trades.copy()
            df_eff['bps_per_hr'] = df_eff['Avg Return (bps)'] / df_eff['Avg Duration (hrs)']
            best_eff = df_eff.loc[df_eff['bps_per_hr'].idxmax()]
            print(f"5. BEST CAPITAL EFFICIENCY: {best_eff['Config']:>12} = {best_eff['bps_per_hr']:.3f} bps/hr")

    print()


def main():
    parser = argparse.ArgumentParser(description='Summarize TWAP Strategy Results')
    parser.add_argument('--year', type=int, default=None,
                        help='Filter by year (e.g., 2025)')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'output_price', 'ratio_twap_trading_analysis')
    output_dir = os.path.join(script_dir, 'output_price', 'summarize_twap_strategies')

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Analyze strategies
    df = analyze_strategies(data_dir, year_filter=args.year)

    # Print summary
    print_summary(df, year_filter=args.year)

    # Save to CSV
    year_suffix = f"_{args.year}" if args.year else "_all"
    output_file = os.path.join(output_dir, f"strategy_summary{year_suffix}.csv")
    df.to_csv(output_file, index=False)
    print(f"Saved: {output_file}")

    return df


if __name__ == "__main__":
    main()
