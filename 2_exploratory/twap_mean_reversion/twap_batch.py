#!/usr/bin/env python3
"""
Batch TWAP Mean-Reversion Trading Analysis (Rust-accelerated).

Runs multiple (window, threshold, exec_delay) configs in a single data load.
TWAP is computed once per unique window size, then shared across all threshold/delay combos.

Usage:
    python twap_batch.py --twap-days 7 14 30 --threshold-bps 5 10 --exec-delay 0 1
    python twap_batch.py --window-blocks 50400 100800 --threshold-bps 5 --exec-delay 1
"""

import argparse
import multiprocessing as mp
import os
import sys
import time
import numpy as np
import pandas as pd

# Import data loading and visualization from existing script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twap_core import (
    load_ratio_data,
    calculate_monthly_stats,
    create_visualization,
    CHAIN_CONFIG,
)


def _generate_plot(job):
    """Worker for parallel plot generation (runs in subprocess)."""
    import matplotlib
    matplotlib.use('Agg')
    from twap_core import calculate_monthly_stats, create_visualization

    stats_tuple = calculate_monthly_stats(
        job['trades'], job['entry_signals'], job['block_signals_df'],
    )
    output_file = create_visualization(
        job['df_slim'], job['trades'], job['entry_signals'], stats_tuple,
        job['twap_days'], job['threshold_bps'], job['window_dir'], job['exec_delay'],
        dpi=job['dpi'],
    )
    return output_file


def main():
    parser = argparse.ArgumentParser(description='Batch TWAP Trading Analysis (Rust-accelerated)')
    parser.add_argument('--chain', type=str, default='mainnet', choices=list(CHAIN_CONFIG.keys()),
                        help='Chain to analyze (default: mainnet)')
    parser.add_argument('--twap-days', type=int, nargs='+', default=None,
                        help='TWAP window sizes in days (converted to blocks per chain)')
    parser.add_argument('--window-blocks', type=int, nargs='+', default=None,
                        help='TWAP window sizes in blocks (overrides --twap-days)')
    parser.add_argument('--threshold-bps', type=float, nargs='+', default=[5, 10],
                        help='Entry thresholds in basis points')
    parser.add_argument('--exec-delay', type=int, nargs='+', default=[1],
                        help='Execution delay in blocks (0=same block, 1=next block)')
    parser.add_argument('--interpolate-lido', action='store_true',
                        help='Use 5-day rolling median interpolation for Lido price')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: auto based on chain and interpolation mode)')
    parser.add_argument('--no-plots', action='store_true',
                        help='Skip visualization, output CSVs only')
    parser.add_argument('--plot-delays', type=int, nargs='+', default=None,
                        help='Only plot these exec delays (default: all). e.g. --plot-delays 1')
    parser.add_argument('--dpi', type=int, default=150,
                        help='Plot DPI (default: 150, use 300 for print quality)')
    args = parser.parse_args()

    chain = args.chain
    blocks_per_day = CHAIN_CONFIG[chain]['blocks_per_day']

    # Determine window sizes
    if args.window_blocks:
        window_blocks_list = args.window_blocks
    elif args.twap_days:
        window_blocks_list = [d * blocks_per_day for d in args.twap_days]
    else:
        window_blocks_list = [d * blocks_per_day for d in [7, 14, 30]]

    # Which delays to plot
    plot_delays = set(args.plot_delays) if args.plot_delays else set(args.exec_delay)

    # Output directory
    if args.output_dir:
        output_dir = args.output_dir
    elif chain != 'mainnet':
        output_dir = f"2_exploratory/twap_mean_reversion/output_price_{chain}/ratio_twap_trading_analysis"
    elif args.interpolate_lido:
        output_dir = "2_exploratory/twap_mean_reversion/output_price_interpolate_lido"
    else:
        output_dir = "2_exploratory/twap_mean_reversion/output_price/ratio_twap_trading_analysis"
    os.makedirs(output_dir, exist_ok=True)

    # Import Rust extension
    try:
        import twap_engine
    except ImportError:
        print("ERROR: twap_engine not found. Build it first:")
        print("  cd 2_exploratory/twap_mean_reversion/rust_ext && maturin develop --release")
        sys.exit(1)

    # Summary
    total_configs = len(window_blocks_list) * len(args.threshold_bps) * len(args.exec_delay)
    print("=" * 70)
    print(f"Batch TWAP Trading Analysis (Rust-accelerated) — {chain}")
    print(f"Window sizes: {window_blocks_list} blocks")
    print(f"  ({[w / blocks_per_day for w in window_blocks_list]} days, {blocks_per_day} blocks/day)")
    print(f"Thresholds: {args.threshold_bps} bps")
    print(f"Exec delays: {args.exec_delay} blocks")
    print(f"Total configs: {total_configs}")
    print(f"Lido mode: {'Interpolated' if args.interpolate_lido else 'Raw'}")
    print(f"Plot delays: {sorted(plot_delays)}, DPI: {args.dpi}")
    print(f"Output: {output_dir}")
    print("=" * 70)

    # Load data once
    t0 = time.time()
    print("\n--- Loading data ---")
    df = load_ratio_data(interpolate_lido=args.interpolate_lido, chain=chain)
    t_load = time.time() - t0
    print(f"Data loaded in {t_load:.1f}s ({len(df):,} blocks)")

    # Extract numpy arrays for Rust
    block_numbers = df['block_number'].values.astype(np.int64)
    ratios = df['ratio'].values.astype(np.float64)
    mid_prices = df['mid_price'].values.astype(np.float64)
    timestamps = df['timestamp'].values.astype(np.int64)

    # Pre-compute downsampled ratio data and percentiles for plots (shared across windows)
    ratio_p01 = float(np.nanpercentile(ratios, 0.1))
    ratio_p999 = float(np.nanpercentile(ratios, 99.9))
    datetime_100 = df['datetime'].values[::100]
    ratio_100 = ratios[::100]

    # Process each window: compute TWAP, run signals, write CSVs, collect plot jobs.
    # Processing one window at a time keeps memory bounded — the TWAP array (~230MB
    # for Base) is freed before the next window starts.
    t_twap_total = 0.0
    t_signals_total = 0.0
    t_csv_total = 0.0
    plot_jobs = []

    for window_blocks in window_blocks_list:
        days_label = window_blocks / blocks_per_day
        if window_blocks % blocks_per_day == 0:
            window_label = f"{int(days_label)}d"
        else:
            window_label = f"{window_blocks}b"

        # --- TWAP ---
        t1 = time.time()
        twap_array = twap_engine.compute_twap(ratios, window_blocks)
        t_twap = time.time() - t1
        t_twap_total += t_twap

        # --- Signal/trade analysis ---
        configs = []
        for threshold in args.threshold_bps:
            for delay in args.exec_delay:
                configs.append({
                    'threshold_bps': float(threshold),
                    'exec_delay': int(delay),
                })

        t2 = time.time()
        results = twap_engine.run_batch(
            block_numbers, ratios, mid_prices, timestamps,
            twap_array, configs,
        )
        t_signals = time.time() - t2
        t_signals_total += t_signals
        print(f"  {window_label}: TWAP {t_twap:.1f}s, signals {t_signals:.1f}s, {len(configs)} configs")

        # --- Write CSVs and collect plot jobs ---
        t3 = time.time()

        # Pre-build slim DataFrame for plots (once per window)
        df_slim = pd.DataFrame({
            'datetime': datetime_100,
            'ratio': ratio_100,
            'twap': twap_array[::100],
        })
        df_slim.attrs['ratio_p01'] = ratio_p01
        df_slim.attrs['ratio_p999'] = ratio_p999

        window_dir = os.path.join(output_dir, window_label)
        os.makedirs(window_dir, exist_ok=True)

        valid = ~np.isnan(twap_array)

        for r in results:
            threshold_bps = r['threshold_bps']
            exec_delay = r['exec_delay']
            trades = r['trades']
            entry_signals = r['entry_signals']
            twap_days = int(days_label) if window_blocks % blocks_per_day == 0 else days_label

            if threshold_bps == int(threshold_bps):
                bps_label = f"{int(threshold_bps)}bps"
            else:
                bps_label = f"{threshold_bps:.1f}bps"

            print(f"    {window_label} {bps_label} d{exec_delay}: "
                  f"{len(trades)} trades, {len(entry_signals)} entry signals, "
                  f"{r['block_signal_count']:,} block signals")

            # Add datetime fields
            for t in trades:
                t['entry_datetime'] = pd.Timestamp(t['entry_timestamp'], unit='s', tz='UTC')
                t['exit_datetime'] = pd.Timestamp(t['exit_timestamp'], unit='s', tz='UTC')
            for s in entry_signals:
                s['entry_datetime'] = pd.Timestamp(s['entry_timestamp'], unit='s', tz='UTC')
                s['exit_datetime'] = pd.Timestamp(s['exit_timestamp'], unit='s', tz='UTC')

            # Save trades CSV
            if trades:
                trades_csv = os.path.join(
                    window_dir,
                    f"twap_{window_label}_{bps_label}_d{exec_delay}_trades.csv"
                )
                pd.DataFrame(trades).to_csv(trades_csv, index=False)

            # Save entry signals CSV
            if entry_signals:
                signals_csv = os.path.join(
                    window_dir,
                    f"twap_{window_label}_{bps_label}_d{exec_delay}_entry_signals.csv"
                )
                pd.DataFrame(entry_signals).to_csv(signals_csv, index=False)

            # Collect plot job (only for selected delays)
            if not args.no_plots and trades and exec_delay in plot_delays:
                twap_arr = twap_array
                threshold_dec = threshold_bps / 10000.0
                above = valid & (ratios > twap_arr * (1 + threshold_dec))
                below = valid & (ratios < twap_arr * (1 - threshold_dec))
                sig_mask = above | below
                sig_indices = np.where(sig_mask)[0]
                if len(sig_indices) > 0:
                    block_signals_df = pd.DataFrame({
                        'block_number': block_numbers[sig_indices],
                        'timestamp': timestamps[sig_indices],
                        'datetime': pd.to_datetime(timestamps[sig_indices], unit='s', utc=True),
                        'ratio': ratios[sig_indices],
                        'twap': twap_arr[sig_indices],
                        'direction': np.where(above[sig_indices], 'short', 'long'),
                    })
                else:
                    block_signals_df = pd.DataFrame()

                plot_jobs.append({
                    'df_slim': df_slim,
                    'trades': trades,
                    'entry_signals': entry_signals,
                    'block_signals_df': block_signals_df,
                    'twap_days': twap_days,
                    'threshold_bps': threshold_bps,
                    'window_dir': window_dir,
                    'exec_delay': exec_delay,
                    'dpi': args.dpi,
                })

        t_csv = time.time() - t3
        t_csv_total += t_csv

        # Free TWAP array before next window
        del twap_array, df_slim

    # Generate plots in parallel
    t4 = time.time()
    if plot_jobs:
        n_workers = min(len(plot_jobs), max(1, (os.cpu_count() or 4) // 2))
        print(f"\n--- Generating {len(plot_jobs)} plots ({n_workers} workers, {args.dpi} DPI) ---")
        with mp.Pool(n_workers) as pool:
            for output_file in pool.imap_unordered(_generate_plot, plot_jobs):
                pass  # progress printed by create_visualization
    t_plots = time.time() - t4
    n_workers = min(len(plot_jobs), max(1, (os.cpu_count() or 4) // 2)) if plot_jobs else 0

    t_total = time.time() - t0

    print(f"\n{'=' * 70}")
    print(f"TIMING SUMMARY")
    print(f"  Data load:      {t_load:.1f}s")
    print(f"  TWAP compute:   {t_twap_total:.1f}s")
    print(f"  Signal/trade:   {t_signals_total:.1f}s")
    print(f"  CSV output:     {t_csv_total:.1f}s")
    print(f"  Plots:          {t_plots:.1f}s ({len(plot_jobs)} plots, {n_workers} workers)")
    print(f"  TOTAL:          {t_total:.1f}s")
    print(f"  Configs run:    {total_configs}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
