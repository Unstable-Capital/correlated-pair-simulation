#!/usr/bin/env python3
"""
Summarize TWAP Mean-Reversion Strategy Results.

Reads all trade and signal CSVs and produces a comparison summary.
Can filter by year.

Usage:
    python twap_summarize.py [--year 2025]
"""

import argparse
import os
import pandas as pd
import numpy as np


def discover_configs(data_dir):
    """Auto-discover configs from trade CSV filenames in data_dir.

    Searches data_dir and its immediate subdirectories (e.g., 7d/, 14d/).
    Matches patterns like: twap_7d_5bps_d1_trades.csv, twap_14d_10bps_d0_trades.csv
    Also supports legacy: twap_7d_5bps_trades.csv (treated as exec_delay=None)
    """
    import re
    new_configs = set()
    legacy_configs = []

    # Collect all trade CSVs from data_dir and its subdirectories
    trade_files = []
    for entry in sorted(os.listdir(data_dir)):
        full = os.path.join(data_dir, entry)
        if os.path.isdir(full):
            for f in sorted(os.listdir(full)):
                if f.endswith('_trades.csv'):
                    trade_files.append((full, f))
        elif entry.endswith('_trades.csv'):
            trade_files.append((data_dir, entry))

    for dirpath, f in trade_files:
        # New format (days): twap_{window}d_{bps}bps_d{delay}_trades.csv
        m = re.match(r'twap_(\d+)d_(\d+)bps_d(\d+)_trades\.csv', f)
        if m:
            w, t, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            new_configs.add((w, t, 'd', d, dirpath))
            continue
        # Block-based format: twap_{blocks}b_{bps}bps_d{delay}_trades.csv
        m = re.match(r'twap_(\d+)b_(\d+)bps_d(\d+)_trades\.csv', f)
        if m:
            w, t, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            new_configs.add((w, t, 'b', d, dirpath))
            continue
        # Legacy format: twap_{window}d_{bps}bps_trades.csv
        m = re.match(r'twap_(\d+)d_(\d+)bps_trades\.csv', f)
        if m:
            legacy_configs.append((int(m.group(1)), int(m.group(2)), dirpath))

    # Sort: days first (by day count), then blocks (by block count)
    days_configs = sorted([c for c in new_configs if c[2] == 'd'], key=lambda x: (x[0], x[1], x[3]))
    block_configs = sorted([c for c in new_configs if c[2] == 'b'], key=lambda x: (x[0], x[1], x[3]))
    configs = days_configs + block_configs
    # Only include legacy configs if no _d0 version exists
    new_keys = {(w, t) for w, t, unit, d, _ in new_configs if unit == 'd'}
    for w, t, dirpath in legacy_configs:
        if (w, t) not in new_keys:
            configs.append((w, t, 'd', None, dirpath))
    return configs


def analyze_strategies(data_dir, year_filter=None):
    """Analyze all TWAP strategy configurations found in data_dir."""

    configs = discover_configs(data_dir)
    if not configs:
        print(f"No trade CSVs found in {data_dir}")
        return pd.DataFrame()

    results = []

    for window, threshold, unit, exec_delay, dirpath in configs:
        wlabel = f"{window}{unit}"
        if exec_delay is not None:
            trades_file = os.path.join(dirpath, f'twap_{wlabel}_{threshold}bps_d{exec_delay}_trades.csv')
            signals_file = os.path.join(dirpath, f'twap_{wlabel}_{threshold}bps_d{exec_delay}_entry_signals.csv')
        else:
            trades_file = os.path.join(dirpath, f'twap_{wlabel}_{threshold}bps_trades.csv')
            signals_file = os.path.join(dirpath, f'twap_{wlabel}_{threshold}bps_entry_signals.csv')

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

        delay_label = f"/d{exec_delay}" if exec_delay is not None else ""
        results.append({
            'Config': f'{wlabel}/{threshold}bps{delay_label}',
            'Window': f'{window}{unit}',
            'Threshold': threshold,
            'Exec Delay': exec_delay if exec_delay is not None else '',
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
    parser.add_argument('--data-dir', type=str, default=None,
                        help='Directory containing trade CSVs (default: output_price/ratio_twap_trading_analysis)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Directory to save output (default: output_price/summarize_twap_strategies)')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = args.data_dir or os.path.join(script_dir, 'output_price', 'ratio_twap_trading_analysis')
    output_dir = args.output_dir or os.path.join(script_dir, 'output_price', 'summarize_twap_strategies')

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
