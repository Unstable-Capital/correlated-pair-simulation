#!/usr/bin/env python3
"""
Compute deduplicated data collection block sets across TWAP profiles.

Three block types (per ANALYSIS_STANDARD.md):
  trade:     entry + exit blocks from completed trades (all profiles)
  signal:    entry blocks from threshold crossover events (all profiles)
  threshold: all blocks within threshold episodes (lowest threshold per window)

Block indices are independent of exec_delay — only d0 files are read.
Delay expansion: d_n extends each interval end by +n blocks.

Output per delay level:
  collection_blocks_d{n}.csv   — merged intervals (type, start_block, end_block)
  collection_summary_d{n}.csv  — per-quarter block counts

Usage:
    python twap_collection_blocks.py
    python twap_collection_blocks.py --max-delay 3
    python twap_collection_blocks.py --windows 7d 14d --thresholds 5 10
"""

import argparse
import os
import re
import numpy as np
import pandas as pd

BLOCK_TIME_DEFAULT = 12  # seconds per block (mainnet)


def discover_d0_files(data_dir):
    """Find all d0 trade/entry_signal CSV pairs.

    Returns: list of (window_label, threshold_bps, trades_path, signals_path)
    """
    results = []
    for root, _dirs, files in os.walk(data_dir):
        for f in sorted(files):
            m = re.match(r'twap_(\d+)(d|b)_(\d+)bps_d0_trades\.csv', f)
            if not m:
                continue
            w, unit, t = int(m.group(1)), m.group(2), int(m.group(3))
            wlabel = f'{w}{unit}'
            sig_f = f.replace('_trades.csv', '_entry_signals.csv')
            results.append((wlabel, t, os.path.join(root, f), os.path.join(root, sig_f)))
    return results


# ---------------------------------------------------------------------------
# Interval helpers  —  each interval is (start_block, end_block)
# ---------------------------------------------------------------------------

def merge_intervals(intervals):
    """Merge overlapping or adjacent intervals. Returns sorted, non-overlapping list."""
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [tuple(m) for m in merged]


def expand_delay(intervals, delay):
    """Expand each interval end by *delay* blocks, then re-merge."""
    if delay == 0:
        return intervals
    return merge_intervals([(s, e + delay) for s, e in intervals])


def count_blocks(intervals):
    """Total block count across all intervals."""
    return sum(e - s + 1 for s, e in intervals)


def count_per_quarter(intervals, quarter_ranges):
    """Count blocks per quarter by intersecting intervals with quarter block ranges.

    quarter_ranges: dict of quarter_str -> (q_start_block, q_end_block)
    Returns: dict of quarter_str -> int
    """
    counts = {}
    for q, (qs, qe) in quarter_ranges.items():
        total = 0
        for s, e in intervals:
            lo = max(s, qs)
            hi = min(e, qe)
            if lo <= hi:
                total += hi - lo + 1
        counts[q] = total
    return counts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Compute deduplicated collection block sets')
    parser.add_argument('--max-delay', type=int, default=0,
                        help='Maximum delay expansion (default: 0, d0 only)')
    parser.add_argument('--windows', type=str, nargs='+', default=None,
                        help='Filter to specific windows (e.g. 7d 14d 150b)')
    parser.add_argument('--thresholds', type=int, nargs='+', default=None,
                        help='Filter to specific thresholds in bps')
    parser.add_argument('--block-time', type=int, default=BLOCK_TIME_DEFAULT,
                        help='Seconds per block (default: 12 for mainnet, use 2 for base)')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--output-dir', type=str, default=None)
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = args.data_dir or os.path.join(
        script_dir, 'output_price', 'ratio_twap_trading_analysis')
    output_dir = args.output_dir or data_dir

    # ── discover & filter ────────────────────────────────────────────────
    files = discover_d0_files(data_dir)
    if not files:
        print(f"No d0 trade files found in {data_dir}")
        return

    if args.windows:
        available = {f[0] for f in files}
        missing = set(args.windows) - available
        if missing:
            raise ValueError(f"Requested windows not in data: {missing}  "
                             f"(available: {sorted(available)})")
        files = [f for f in files if f[0] in args.windows]

    if args.thresholds:
        available = {f[1] for f in files}
        missing = set(args.thresholds) - available
        if missing:
            raise ValueError(f"Requested thresholds not in data: {missing}  "
                             f"(available: {sorted(available)})")
        files = [f for f in files if f[1] in args.thresholds]

    if not files:
        print("No files remain after filtering")
        return

    # ── determine lowest threshold per window (for threshold blocks) ─────
    window_min_threshold = {}
    for wlabel, threshold, _, _ in files:
        if wlabel not in window_min_threshold or threshold < window_min_threshold[wlabel]:
            window_min_threshold[wlabel] = threshold

    print(f"Profiles: {len(files)}")
    print(f"Windows: {sorted(set(f[0] for f in files))}")
    print(f"Thresholds: {sorted(set(f[1] for f in files))} bps")
    print(f"Lowest threshold per window (for threshold blocks): {window_min_threshold}")
    print()

    # ── collect d0 intervals ─────────────────────────────────────────────
    trade_ivs = []      # point intervals: (block, block)
    signal_ivs = []     # point intervals
    threshold_ivs = []  # range intervals

    # Anchor for block→timestamp mapping (first CSV we read)
    anchor_block = None
    anchor_ts = None

    for wlabel, threshold, trades_path, signals_path in files:
        # ── trade blocks: entry + exit from all profiles ─────────────
        if os.path.exists(trades_path):
            tdf = pd.read_csv(trades_path, usecols=['entry_block', 'exit_block',
                                                     'entry_timestamp'])
            if anchor_block is None and len(tdf) > 0:
                anchor_block = int(tdf['entry_block'].iloc[0])
                anchor_ts = int(tdf['entry_timestamp'].iloc[0])

            for _, row in tdf.iterrows():
                eb, xb = int(row['entry_block']), int(row['exit_block'])
                trade_ivs.append((eb, eb))
                trade_ivs.append((xb, xb))

        # ── signal blocks: entry from all profiles ───────────────────
        if os.path.exists(signals_path):
            sdf = pd.read_csv(signals_path, usecols=['entry_block', 'exit_block',
                                                      'entry_timestamp'])
            if anchor_block is None and len(sdf) > 0:
                anchor_block = int(sdf['entry_block'].iloc[0])
                anchor_ts = int(sdf['entry_timestamp'].iloc[0])

            for _, row in sdf.iterrows():
                eb = int(row['entry_block'])
                signal_ivs.append((eb, eb))

            # ── threshold blocks: range from lowest threshold only ───
            if threshold == window_min_threshold[wlabel]:
                for _, row in sdf.iterrows():
                    eb, xb = int(row['entry_block']), int(row['exit_block'])
                    threshold_ivs.append((eb, xb))

    # Merge d0 base intervals
    trade_ivs = merge_intervals(trade_ivs)
    signal_ivs = merge_intervals(signal_ivs)
    threshold_ivs = merge_intervals(threshold_ivs)

    print("d0 base intervals:")
    print(f"  trade:     {len(trade_ivs):,} intervals, {count_blocks(trade_ivs):,} blocks")
    print(f"  signal:    {len(signal_ivs):,} intervals, {count_blocks(signal_ivs):,} blocks")
    print(f"  threshold: {len(threshold_ivs):,} intervals, {count_blocks(threshold_ivs):,} blocks")

    combined_d0 = merge_intervals(trade_ivs + signal_ivs + threshold_ivs)
    print(f"  combined:  {len(combined_d0):,} intervals, {count_blocks(combined_d0):,} blocks")

    if anchor_block is None:
        print("No data found — nothing to output")
        return

    # ── build quarter block ranges from anchor ───────────────────────────
    # Collect all block numbers to find data range
    all_blocks = []
    for s, e in trade_ivs + signal_ivs + threshold_ivs:
        all_blocks.extend([s, e])
    min_block, max_block = min(all_blocks), max(all_blocks)
    block_time = args.block_time
    min_ts = anchor_ts + (min_block - anchor_block) * block_time
    max_ts = anchor_ts + (max_block - anchor_block) * block_time

    start_q = pd.Timestamp(min_ts, unit='s').to_period('Q')
    end_q = pd.Timestamp(max_ts, unit='s').to_period('Q')
    quarters = pd.period_range(start_q, end_q, freq='Q')

    quarter_ranges = {}
    for q in quarters:
        qs_ts = int(q.start_time.timestamp())
        qe_ts = int(q.end_time.timestamp())
        qs_block = anchor_block + (qs_ts - anchor_ts) // block_time
        qe_block = anchor_block + (qe_ts - anchor_ts) // block_time
        quarter_ranges[str(q)] = (qs_block, qe_block)

    # ── generate output for each delay level ─────────────────────────────
    os.makedirs(output_dir, exist_ok=True)

    for delay in range(args.max_delay + 1):
        t_exp = expand_delay(trade_ivs, delay)
        s_exp = expand_delay(signal_ivs, delay)
        th_exp = expand_delay(threshold_ivs, delay)
        combined = merge_intervals(t_exp + s_exp + th_exp)

        # ── interval CSV ─────────────────────────────────────────────
        rows = []
        for s, e in t_exp:
            rows.append({'type': 'trade', 'start_block': s, 'end_block': e})
        for s, e in s_exp:
            rows.append({'type': 'signal', 'start_block': s, 'end_block': e})
        for s, e in th_exp:
            rows.append({'type': 'threshold', 'start_block': s, 'end_block': e})

        df_out = pd.DataFrame(rows).sort_values('start_block').reset_index(drop=True)
        blocks_path = os.path.join(output_dir, f'collection_blocks_d{delay}.csv')
        df_out.to_csv(blocks_path, index=False)

        # ── per-quarter summary CSV ──────────────────────────────────
        t_q = count_per_quarter(t_exp, quarter_ranges)
        s_q = count_per_quarter(s_exp, quarter_ranges)
        th_q = count_per_quarter(th_exp, quarter_ranges)
        c_q = count_per_quarter(combined, quarter_ranges)

        summary_rows = []
        for q in sorted(quarter_ranges):
            summary_rows.append({
                'quarter': q,
                'trade_blocks': t_q.get(q, 0),
                'signal_blocks': s_q.get(q, 0),
                'threshold_blocks': th_q.get(q, 0),
                'combined_blocks': c_q.get(q, 0),
            })
        summary_path = os.path.join(output_dir, f'collection_summary_d{delay}.csv')
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

        # ── print ────────────────────────────────────────────────────
        print(f"\nd{delay}:")
        print(f"  trade:     {count_blocks(t_exp):>10,} blocks  ({len(t_exp):,} intervals)")
        print(f"  signal:    {count_blocks(s_exp):>10,} blocks  ({len(s_exp):,} intervals)")
        print(f"  threshold: {count_blocks(th_exp):>10,} blocks  ({len(th_exp):,} intervals)")
        print(f"  combined:  {count_blocks(combined):>10,} blocks  ({len(combined):,} intervals)")
        print(f"  Saved: {blocks_path}")
        print(f"  Saved: {summary_path}")


if __name__ == "__main__":
    main()
