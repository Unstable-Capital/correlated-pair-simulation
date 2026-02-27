#!/usr/bin/env python3
"""
Quarterly breakdown of TWAP strategy returns.

Reads all trade CSVs and produces annualized returns per quarter.
Output: one panel per quarter, rows = window/threshold, columns = exec_delay.

Usage:
    python twap_quarterly.py [--delays 0 1 2 3] [--threshold 5 10]
"""

import argparse
import os
import re
import pandas as pd
import numpy as np


def discover_trade_files(data_dir):
    """Find all trade CSVs recursively under data_dir, paired with entry_signals."""
    results = []
    for root, dirs, files in os.walk(data_dir):
        for f in sorted(files):
            # Days format: twap_{N}d_{T}bps_d{D}_trades.csv
            m = re.match(r'twap_(\d+)d_(\d+)bps_d(\d+)_trades\.csv', f)
            if m:
                w, t, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                sig_f = f.replace('_trades.csv', '_entry_signals.csv')
                sig_path = os.path.join(root, sig_f)
                results.append((f'{w}d', w * 7200, t, d, os.path.join(root, f), sig_path))
                continue
            # Blocks format: twap_{N}b_{T}bps_d{D}_trades.csv
            m = re.match(r'twap_(\d+)b_(\d+)bps_d(\d+)_trades\.csv', f)
            if m:
                w, t, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                sig_f = f.replace('_trades.csv', '_entry_signals.csv')
                sig_path = os.path.join(root, sig_f)
                results.append((f'{w}b', w, t, d, os.path.join(root, f), sig_path))
    return results


def _fmt_k(n):
    """Format large numbers with k suffix."""
    return f'{n / 1000:.0f}k' if n >= 1000 else str(n)


def _fmt_collection(trade, signal, threshold):
    """Format collection row: t:500 s:800 th:50k"""
    return f't:{_fmt_k(trade)} s:{_fmt_k(signal)} th:{_fmt_k(threshold)}'


def format_cell(ann_pct, n_block_signals, n_signals, n_trades, avg_bps):
    """Format: 55.5% (12k, 42, 7, 5.1bps)
    Fields: ann_pct (block_signals, entry_signals, trades, avg_bps)
    """
    if n_block_signals >= 1000:
        bs_str = f'{n_block_signals / 1000:.0f}k'
    else:
        bs_str = str(n_block_signals)
    return f'{ann_pct:.1f}% ({bs_str}, {n_signals}, {n_trades}, {avg_bps:.1f}bps)'


def main():
    parser = argparse.ArgumentParser(description='Quarterly TWAP Strategy Summary')
    parser.add_argument('--delays', type=int, nargs='+', default=[0, 1, 2, 3],
                        help='Exec delays to include (default: 0 1 2 3)')
    parser.add_argument('--threshold', type=int, nargs='+', default=None,
                        help='Filter to specific threshold(s) in bps')
    parser.add_argument('--data-dir', type=str, default=None,
                        help='Directory containing trade CSVs (default: output_price/ratio_twap_trading_analysis)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Directory to save output (default: output_price/summarize_twap_strategies)')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = args.data_dir or os.path.join(script_dir, 'output_price', 'ratio_twap_trading_analysis')
    output_dir = args.output_dir or os.path.join(script_dir, 'output_price', 'summarize_twap_strategies')
    os.makedirs(output_dir, exist_ok=True)

    trade_files = discover_trade_files(data_dir)
    if not trade_files:
        print("No trade files found")
        return

    # Filter
    trade_files = [t for t in trade_files if t[3] in args.delays]
    if args.threshold:
        trade_files = [t for t in trade_files if t[2] in args.threshold]

    # Load all trades and entry signals
    all_trades = []
    all_signals = []
    for wlabel, wblocks, threshold, delay, filepath, sig_path in trade_files:
        df = pd.read_csv(filepath)
        df['entry_datetime'] = pd.to_datetime(df['entry_datetime'])
        df['window'] = wlabel
        df['window_blocks'] = wblocks
        df['threshold_bps'] = threshold
        df['exec_delay'] = delay
        all_trades.append(df)

        if os.path.exists(sig_path):
            sdf = pd.read_csv(sig_path)
            sdf['entry_datetime'] = pd.to_datetime(sdf['entry_datetime'])
            sdf['window'] = wlabel
            sdf['window_blocks'] = wblocks
            sdf['threshold_bps'] = threshold
            sdf['exec_delay'] = delay
            all_signals.append(sdf)

    trades = pd.concat(all_trades, ignore_index=True)
    trades['quarter'] = trades['entry_datetime'].dt.to_period('Q').astype(str)

    signals = pd.concat(all_signals, ignore_index=True) if all_signals else pd.DataFrame()
    if len(signals) > 0:
        signals['quarter'] = signals['entry_datetime'].dt.to_period('Q').astype(str)

    # Load collection summaries (produced by twap_collection_blocks.py)
    # delay -> quarter -> {trade, signal, threshold, combined}
    collection = {}
    for d in range(max(args.delays) + 1):
        summary_path = os.path.join(data_dir, f'collection_summary_d{d}.csv')
        if os.path.exists(summary_path):
            cdf = pd.read_csv(summary_path)
            collection[d] = {}
            for _, row in cdf.iterrows():
                collection[d][row['quarter']] = {
                    'trade': int(row['trade_blocks']),
                    'signal': int(row['signal_blocks']),
                    'threshold': int(row['threshold_blocks']),
                    'combined': int(row['combined_blocks']),
                }

    # Derive per-quarter block signal counts from entry_signals
    # Each entry_signal spans entry_block_idx..exit_block_idx = one threshold episode.
    # Block signals are delay-independent, so deduplicate across exec_delays.
    block_signal_lookup = {}  # (window, threshold_bps, quarter) -> count
    if len(signals) > 0:
        signals['block_count'] = signals['exit_block_idx'] - signals['entry_block_idx']
        sig_dedup = signals.drop_duplicates(subset=['window', 'threshold_bps', 'entry_block_idx'])
        for (w, t, q), grp in sig_dedup.groupby(['window', 'threshold_bps', 'quarter']):
            block_signal_lookup[(w, t, q)] = int(grp['block_count'].sum())

    # Sort windows by block count
    window_order = sorted(trades[['window', 'window_blocks']].drop_duplicates().values.tolist(),
                          key=lambda x: x[1])
    window_labels = [w[0] for w in window_order]
    thresholds = sorted(trades['threshold_bps'].unique())
    delays = sorted(args.delays)
    quarters = sorted(trades['quarter'].unique())

    # Build config labels: window/threshold
    config_labels = []
    for wlabel in window_labels:
        for t in thresholds:
            config_labels.append((wlabel, t, f'{wlabel}/{int(t)}bps'))

    # Compute stats for all combos
    # (config_label, delay, quarter) -> (ann_pct, n_block_signals, n_signals, n_trades, avg_bps, win_pct)
    stats = {}
    for wlabel, threshold, clabel in config_labels:
        for delay in delays:
            for q in quarters:
                mask = ((trades['window'] == wlabel) &
                        (trades['threshold_bps'] == threshold) &
                        (trades['exec_delay'] == delay) &
                        (trades['quarter'] == q))
                qt = trades[mask]
                if len(qt) > 0:
                    total_bps = qt['bps_return'].sum()
                    ann_pct = total_bps / 10000 * 100 * 4
                    avg_bps = qt['bps_return'].mean()
                    win_pct = (qt['bps_return'] > 0).mean() * 100
                    n_block_signals = block_signal_lookup.get((wlabel, threshold, q), 0)

                    # Count entry signals for this config/quarter
                    n_signals = 0
                    if len(signals) > 0:
                        sig_mask = ((signals['window'] == wlabel) &
                                    (signals['threshold_bps'] == threshold) &
                                    (signals['exec_delay'] == delay) &
                                    (signals['quarter'] == q))
                        n_signals = sig_mask.sum()

                    stats[(clabel, delay, q)] = (ann_pct, n_block_signals, n_signals, len(qt), avg_bps, win_pct)

    # Build delay column headers
    delay_headers = [f'd{d}' for d in delays]

    # Print and build markdown
    md_lines = ['# Quarterly TWAP Strategy Summary', '']

    # Also an "All Time" panel
    all_quarters = ['All Time'] + quarters

    for q in all_quarters:
        # Section header
        md_lines.append(f'## {q}')
        md_lines.append('')

        # Table header
        header = '| Window |'
        separator = '|--------|'
        for dh in delay_headers:
            header += f' {dh} |'
            separator += '------|'
        md_lines.append(header)
        md_lines.append(separator)

        # Console header
        print()
        print(f'{"=" * 40}  {q}  {"=" * 40}')
        col_w = 36
        console_header = f'{"Window":>14}'
        for dh in delay_headers:
            console_header += f'  {dh:>{col_w}}'
        print(console_header)
        print('-' * len(console_header))

        for wlabel, threshold, clabel in config_labels:
            md_row = f'| {clabel} |'
            console_row = f'{clabel:>14}'

            for delay in delays:
                if q == 'All Time':
                    # Aggregate across all quarters
                    mask = ((trades['window'] == wlabel) &
                            (trades['threshold_bps'] == threshold) &
                            (trades['exec_delay'] == delay))
                    qt = trades[mask]
                    if len(qt) > 0:
                        total_bps = qt['bps_return'].sum()
                        ann_pct = total_bps / 10000 * 100
                        avg_bps = qt['bps_return'].mean()
                        total_block_signals = sum(
                            block_signal_lookup.get((wlabel, threshold, qq), 0)
                            for qq in quarters
                        )

                        total_signals = 0
                        if len(signals) > 0:
                            sig_mask = ((signals['window'] == wlabel) &
                                        (signals['threshold_bps'] == threshold) &
                                        (signals['exec_delay'] == delay))
                            total_signals = sig_mask.sum()

                        cell = format_cell(ann_pct, total_block_signals, total_signals, len(qt), avg_bps)
                    else:
                        cell = '—'
                else:
                    key = (clabel, delay, q)
                    if key in stats:
                        ann_pct, n_blocks, n_signals, n, avg_bps, win_pct = stats[key]
                        cell = format_cell(ann_pct, n_blocks, n_signals, n, avg_bps)
                    else:
                        cell = '—'

                md_row += f' {cell} |'
                console_row += f'  {cell:>{col_w}}'

            md_lines.append(md_row)
            print(console_row)

        # Collection blocks row (cross-profile deduplicated counts)
        if collection:
            md_coll = '| COLLECTION |'
            console_coll = f'{"COLLECTION":>14}'
            for delay in delays:
                if delay not in collection:
                    cell = '—'
                elif q == 'All Time':
                    t_sum = sum(collection[delay].get(qq, {}).get('trade', 0) for qq in quarters)
                    s_sum = sum(collection[delay].get(qq, {}).get('signal', 0) for qq in quarters)
                    th_sum = sum(collection[delay].get(qq, {}).get('threshold', 0) for qq in quarters)
                    cell = _fmt_collection(t_sum, s_sum, th_sum)
                else:
                    c = collection[delay].get(q, {})
                    if c:
                        cell = _fmt_collection(c['trade'], c['signal'], c['threshold'])
                    else:
                        cell = '—'
                md_coll += f' {cell} |'
                console_coll += f'  {cell:>{col_w}}'
            md_lines.append(md_coll)
            print(console_coll)

        md_lines.append('')
        print()

    # Save markdown
    md_path = os.path.join(output_dir, 'quarterly_summary.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(md_lines))
    print(f'Saved: {md_path}')

    # Save CSV (long format for easy analysis)
    csv_rows = []
    for wlabel, threshold, clabel in config_labels:
        for delay in delays:
            for q in quarters:
                key = (clabel, delay, q)
                if key in stats:
                    ann_pct, n_block_signals, n_signals, n, avg_bps, win_pct = stats[key]
                    csv_rows.append({
                        'Config': clabel,
                        'Window': wlabel,
                        'Threshold': threshold,
                        'Exec Delay': delay,
                        'Quarter': q,
                        'Block Signals': n_block_signals,
                        'Entry Signals': n_signals,
                        'Ann Pct': round(ann_pct, 1),
                        'Trades': n,
                        'Avg Bps': round(avg_bps, 2),
                        'Win Pct': round(win_pct, 1),
                    })

    csv_path = os.path.join(output_dir, 'quarterly_summary.csv')
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(f'Saved: {csv_path}')

    # Save per-delay wide-format CSVs (one row per config, columns per quarter)
    for delay in delays:
        wide_rows = []
        for wlabel, threshold, clabel in config_labels:
            row = {'Config': clabel}
            for q in quarters:
                key = (clabel, delay, q)
                if key in stats:
                    ann_pct, n_block_signals, n_signals, n, avg_bps, win_pct = stats[key]
                    row[f'{q}_block_signals'] = n_block_signals
                    row[f'{q}_signals'] = n_signals
                    row[f'{q}_ann_pct'] = round(ann_pct, 1)
                    row[f'{q}_trades'] = n
                    row[f'{q}_win_pct'] = round(win_pct, 1)
                else:
                    row[f'{q}_block_signals'] = ''
                    row[f'{q}_signals'] = ''
                    row[f'{q}_ann_pct'] = ''
                    row[f'{q}_trades'] = ''
                    row[f'{q}_win_pct'] = ''
            wide_rows.append(row)
        wide_path = os.path.join(output_dir, f'quarterly_summary_d{delay}.csv')
        pd.DataFrame(wide_rows).to_csv(wide_path, index=False)
        print(f'Saved: {wide_path}')


if __name__ == "__main__":
    main()
