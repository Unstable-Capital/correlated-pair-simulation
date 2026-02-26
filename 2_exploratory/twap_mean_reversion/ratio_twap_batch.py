#!/usr/bin/env python3
"""
Batch TWAP Mean-Reversion Trading Analysis (Rust-accelerated).

Runs multiple (window, threshold, exec_delay) configs in a single data load.
TWAP is computed once per unique window size, then shared across all threshold/delay combos.

Usage:
    python ratio_twap_batch.py --twap-days 7 14 30 --threshold-bps 5 10 --exec-delay 0 1
    python ratio_twap_batch.py --window-blocks 50400 100800 --threshold-bps 5 --exec-delay 1
"""

import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

# Import data loading and visualization from existing script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ratio_twap_trading_analysis import (
    load_ratio_data,
    calculate_monthly_stats,
    create_visualization,
)

BLOCKS_PER_DAY = 7200


def main():
    parser = argparse.ArgumentParser(description='Batch TWAP Trading Analysis (Rust-accelerated)')
    parser.add_argument('--twap-days', type=int, nargs='+', default=None,
                        help='TWAP window sizes in days (converted to blocks via 7200 blocks/day)')
    parser.add_argument('--window-blocks', type=int, nargs='+', default=None,
                        help='TWAP window sizes in blocks (overrides --twap-days)')
    parser.add_argument('--threshold-bps', type=float, nargs='+', default=[5, 10],
                        help='Entry thresholds in basis points')
    parser.add_argument('--exec-delay', type=int, nargs='+', default=[1],
                        help='Execution delay in blocks (0=same block, 1=next block)')
    parser.add_argument('--interpolate-lido', action='store_true',
                        help='Use 5-day rolling median interpolation for Lido price')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: auto based on interpolation mode)')
    parser.add_argument('--no-plots', action='store_true',
                        help='Skip visualization, output CSVs only')
    args = parser.parse_args()

    # Determine window sizes
    if args.window_blocks:
        window_blocks_list = args.window_blocks
    elif args.twap_days:
        window_blocks_list = [d * BLOCKS_PER_DAY for d in args.twap_days]
    else:
        window_blocks_list = [d * BLOCKS_PER_DAY for d in [7, 14, 30]]

    # Output directory
    if args.output_dir:
        output_dir = args.output_dir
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
    print("Batch TWAP Trading Analysis (Rust-accelerated)")
    print(f"Window sizes: {window_blocks_list} blocks")
    print(f"  ({[w // BLOCKS_PER_DAY for w in window_blocks_list]} days)")
    print(f"Thresholds: {args.threshold_bps} bps")
    print(f"Exec delays: {args.exec_delay} blocks")
    print(f"Total configs: {total_configs}")
    print(f"Lido mode: {'Interpolated' if args.interpolate_lido else 'Raw'}")
    print(f"Output: {output_dir}")
    print("=" * 70)

    # Load data once
    t0 = time.time()
    print("\n--- Loading data ---")
    df = load_ratio_data(interpolate_lido=args.interpolate_lido)
    t_load = time.time() - t0
    print(f"Data loaded in {t_load:.1f}s ({len(df):,} blocks)")

    # Extract numpy arrays for Rust
    block_numbers = df['block_number'].values.astype(np.int64)
    ratios = df['ratio'].values.astype(np.float64)
    mid_prices = df['mid_price'].values.astype(np.float64)
    timestamps = df['timestamp'].values.astype(np.int64)

    # Compute all TWAPs in parallel (one per unique window size)
    print(f"\n--- Computing TWAPs for {len(window_blocks_list)} window sizes (parallel) ---")
    t1 = time.time()
    twap_arrays = twap_engine.compute_twap_batch(ratios, window_blocks_list)
    t_twap = time.time() - t1
    print(f"TWAP computation: {t_twap:.1f}s")

    # Map window_blocks -> TWAP array
    twap_map = dict(zip(window_blocks_list, twap_arrays))

    # Group configs by window size and run signal/trade loops
    print(f"\n--- Running signal/trade analysis ---")
    t2 = time.time()
    all_results = []

    for window_blocks in window_blocks_list:
        twap_array = twap_map[window_blocks]
        days_label = window_blocks / BLOCKS_PER_DAY

        # Build configs for this window
        configs = []
        for threshold in args.threshold_bps:
            for delay in args.exec_delay:
                configs.append({
                    'threshold_bps': float(threshold),
                    'exec_delay': int(delay),
                })

        print(f"  Window {window_blocks:,} blocks ({days_label:.0f}d): {len(configs)} configs...", end=" ", flush=True)
        t_start = time.time()
        results = twap_engine.run_batch(
            block_numbers, ratios, mid_prices, timestamps,
            twap_array, configs,
        )
        t_batch = time.time() - t_start
        print(f"{t_batch:.1f}s")

        # Attach window info and TWAP to results
        for r in results:
            r['window_blocks'] = window_blocks
            r['twap_array'] = twap_array
        all_results.extend(results)

    t_signals = time.time() - t2
    print(f"Signal/trade analysis: {t_signals:.1f}s")

    # Write outputs — group by window to avoid redundant df.copy()
    print(f"\n--- Writing outputs ---")
    t3 = time.time()
    prev_window_blocks = None
    df_with_twap = None

    for r in all_results:
        window_blocks = r['window_blocks']
        threshold_bps = r['threshold_bps']
        exec_delay = r['exec_delay']
        twap_days = window_blocks // BLOCKS_PER_DAY if window_blocks % BLOCKS_PER_DAY == 0 else window_blocks / BLOCKS_PER_DAY

        # Use days label if it's a clean multiple, otherwise use blocks
        if window_blocks % BLOCKS_PER_DAY == 0:
            window_label = f"{int(twap_days)}d"
        else:
            window_label = f"{window_blocks}b"

        # Format bps label: use int if whole number, otherwise one decimal
        if threshold_bps == int(threshold_bps):
            bps_label = f"{int(threshold_bps)}bps"
        else:
            bps_label = f"{threshold_bps:.1f}bps"

        trades = r['trades']
        entry_signals = r['entry_signals']

        print(f"  {window_label} {bps_label} d{exec_delay}: "
              f"{len(trades)} trades, {len(entry_signals)} entry signals, "
              f"{r['block_signal_count']:,} block signals")

        # Add datetime fields derived from timestamps (needed by stats/viz)
        for t in trades:
            t['entry_datetime'] = pd.Timestamp(t['entry_timestamp'], unit='s', tz='UTC')
            t['exit_datetime'] = pd.Timestamp(t['exit_timestamp'], unit='s', tz='UTC')
        for s in entry_signals:
            s['entry_datetime'] = pd.Timestamp(s['entry_timestamp'], unit='s', tz='UTC')
            s['exit_datetime'] = pd.Timestamp(s['exit_timestamp'], unit='s', tz='UTC')

        # Save trades CSV
        if trades:
            trades_csv = os.path.join(
                output_dir,
                f"twap_{window_label}_{bps_label}_d{exec_delay}_trades.csv"
            )
            pd.DataFrame(trades).to_csv(trades_csv, index=False)

        # Save entry signals CSV
        if entry_signals:
            signals_csv = os.path.join(
                output_dir,
                f"twap_{window_label}_{bps_label}_d{exec_delay}_entry_signals.csv"
            )
            pd.DataFrame(entry_signals).to_csv(signals_csv, index=False)

        # Generate plot
        if not args.no_plots and trades:
            # Reuse df_with_twap if same window, otherwise copy once per window
            if window_blocks != prev_window_blocks:
                df_with_twap = df.copy()
                df_with_twap['twap'] = r['twap_array']
                prev_window_blocks = window_blocks

            # Derive block signals via vectorized numpy comparison
            twap_arr = r['twap_array']
            valid = ~np.isnan(twap_arr)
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

            stats_tuple = calculate_monthly_stats(trades, entry_signals, block_signals_df)
            create_visualization(
                df_with_twap, trades, entry_signals, stats_tuple,
                twap_days, threshold_bps, output_dir, exec_delay
            )

    t_output = time.time() - t3
    t_total = time.time() - t0

    print(f"\n{'=' * 70}")
    print(f"TIMING SUMMARY")
    print(f"  Data load:      {t_load:.1f}s")
    print(f"  TWAP compute:   {t_twap:.1f}s")
    print(f"  Signal/trade:   {t_signals:.1f}s")
    print(f"  Output/plots:   {t_output:.1f}s")
    print(f"  TOTAL:          {t_total:.1f}s")
    print(f"  Configs run:    {total_configs}")
    print(f"  Avg per config: {t_total / total_configs:.1f}s")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
