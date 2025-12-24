#!/usr/bin/env python3
"""
Run batch simulations with multiple parameter combinations in parallel.

Supports command-line parameters for:
- Percentile pairs (upper/lower): 90/10, 95/5, 98/2
- Time horizons: 7, 14, 30 days
- Floor bps: 10, 15, 20
"""
import os
import sys

# Add parent directory and 3_trade_strategy to path
_parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _parent_dir)
sys.path.insert(0, os.path.join(_parent_dir, '3_trade_strategy'))

import time
import threading
import argparse
import concurrent.futures
import pandas as pd
import numpy as np
from collections import defaultdict

import mean_reversion

# Global lock to serialize plotting calls
plot_lock = threading.Lock()


def generate_scenario_markdown(scenario, stats, signal_analysis, trade_bps_analysis, output_dir):
    """
    Generate individual markdown summary for a single scenario.
    """
    horizon_days = scenario['horizon_days']
    upper_pct = scenario['upper_pct']
    lower_pct = scenario['lower_pct']
    floor_bps = scenario['floor_bps']

    md = f"""# Signal Period Analysis - Scenario Summary

**Parameters:** horizon={horizon_days}d, upper={upper_pct}th percentile, lower={lower_pct}th percentile, floor={floor_bps} bps

---

## Trade Summary

| Metric | Value |
|--------|-------|
| Total trades | {stats.get('Total trades', 0)} |
| Average trades per day | {stats.get('Average trades per day', 0):.3f} |
| Hit rate (% positive) | {stats.get('Hit rate (% positive trades)', 0):.1f}% |
| Average holding period | {stats.get('Average holding period (minutes)', 0):.0f} min |
| Annualized return | {stats.get('Annualized return (%)', 0):.1f}% |

---

## Trade BPS Analysis: Signal vs Realized

| Metric | Count | Avg | p10 | p25 | Median | p75 | p90 |
|--------|-------|-----|-----|-----|--------|-----|-----|
| **Signal BPS** | {trade_bps_analysis.get('trade_count', 0)} | {trade_bps_analysis.get('signal_bps_avg', 0):.1f} | {trade_bps_analysis.get('signal_bps_p10', 0):.1f} | {trade_bps_analysis.get('signal_bps_p25', 0):.1f} | {trade_bps_analysis.get('signal_bps_median', 0):.1f} | {trade_bps_analysis.get('signal_bps_p75', 0):.1f} | {trade_bps_analysis.get('signal_bps_p90', 0):.1f} |
| **Realized BPS** | {trade_bps_analysis.get('trade_count', 0)} | {trade_bps_analysis.get('realized_bps_avg', 0):.1f} | {trade_bps_analysis.get('realized_bps_p10', 0):.1f} | {trade_bps_analysis.get('realized_bps_p25', 0):.1f} | {trade_bps_analysis.get('realized_bps_median', 0):.1f} | {trade_bps_analysis.get('realized_bps_p75', 0):.1f} | {trade_bps_analysis.get('realized_bps_p90', 0):.1f} |

---

## Outside Periods: Missed Opportunities

| Metric | Value |
|--------|-------|
| Total outside signal periods | {signal_analysis.get('total_outside_periods', 0):,} |
| Periods with max_bps > floor | {signal_analysis.get('outside_above_floor', 0)} ({signal_analysis.get('outside_above_floor_pct', 0):.1f}%) |

### Distribution of Missed BPS (outside periods with max_bps > floor)

| Avg | p10 | p25 | Median | p75 | p90 | Max |
|-----|-----|-----|--------|-----|-----|-----|
| {signal_analysis.get('outside_missed_avg_bps', 0):.1f} | {signal_analysis.get('outside_missed_p10_bps', 0):.1f} | {signal_analysis.get('outside_missed_p25_bps', 0):.1f} | {signal_analysis.get('outside_missed_median_bps', 0):.1f} | {signal_analysis.get('outside_missed_p75_bps', 0):.1f} | {signal_analysis.get('outside_missed_p90_bps', 0):.1f} | {signal_analysis.get('outside_missed_max_bps', 0):.1f} |

---

## Inside Periods: Capture Efficiency

| Metric | Value |
|--------|-------|
| Total inside signal periods | {signal_analysis.get('total_inside_periods', 0):,} |
| Periods with trade placed | {signal_analysis.get('inside_traded', 0)} |
| Periods with NO trade but max > floor | {signal_analysis.get('inside_not_traded_but_opportunity', 0)} |

### Distribution of BPS Left on Table (max - entry)

| Avg | p10 | p25 | Median | p75 | p90 |
|-----|-----|-----|--------|-----|-----|
| {signal_analysis.get('inside_missed_avg_bps', 0):.2f} | {signal_analysis.get('inside_missed_p10_bps', 0):.2f} | {signal_analysis.get('inside_missed_p25_bps', 0):.2f} | {signal_analysis.get('inside_missed_median_bps', 0):.2f} | {signal_analysis.get('inside_missed_p75_bps', 0):.2f} | {signal_analysis.get('inside_missed_p90_bps', 0):.2f} |

### Distribution of Capture Efficiency (entry/max %)

| Avg | p10 | p25 | Median | p75 | p90 |
|-----|-----|-----|--------|-----|-----|
| {signal_analysis.get('inside_capture_avg_pct', 0):.1f}% | {signal_analysis.get('inside_capture_p10_pct', 0):.1f}% | {signal_analysis.get('inside_capture_p25_pct', 0):.1f}% | {signal_analysis.get('inside_capture_median_pct', 0):.1f}% | {signal_analysis.get('inside_capture_p75_pct', 0):.1f}% | {signal_analysis.get('inside_capture_p90_pct', 0):.1f}% |

---

## Definitions

| Metric | Description |
|--------|-------------|
| **Signal BPS** | `abs((signal - mu) / mu) * 10000` - deviation from rolling mean at entry |
| **Realized BPS** | `trade_percentage_return * 100` - actual trade return |
| **Missed BPS** | Signal BPS in outside periods where max exceeded floor |
| **Left on Table** | Difference between max signal BPS during period and entry signal BPS |
| **Capture %** | `entry_bps / max_bps * 100` - how much of peak was captured at entry |
"""

    md_file = os.path.join(output_dir, "analysis.md")
    with open(md_file, 'w') as f:
        f.write(md)
    return md_file


def compute_trade_bps_analysis(trades):
    """
    Compute percentile analysis comparing signal bps at entry vs realized bps.

    Returns dict with full percentile suite for both metrics.
    """
    analysis = {
        'trade_count': 0,
        # Signal BPS at entry (bps_diff_from_mean when trade was placed)
        'signal_bps_avg': 0.0,
        'signal_bps_p10': 0.0,
        'signal_bps_p25': 0.0,
        'signal_bps_median': 0.0,
        'signal_bps_p75': 0.0,
        'signal_bps_p90': 0.0,
        # Realized BPS (actual trade return in bps)
        'realized_bps_avg': 0.0,
        'realized_bps_p10': 0.0,
        'realized_bps_p25': 0.0,
        'realized_bps_median': 0.0,
        'realized_bps_p75': 0.0,
        'realized_bps_p90': 0.0,
    }

    if not trades:
        return analysis

    trades_df = pd.DataFrame(trades)
    analysis['trade_count'] = len(trades_df)

    # Signal BPS at entry
    if 'entry_bps_diff' in trades_df.columns:
        signal_bps = trades_df['entry_bps_diff']
        analysis['signal_bps_avg'] = signal_bps.mean()
        analysis['signal_bps_p10'] = signal_bps.quantile(0.10)
        analysis['signal_bps_p25'] = signal_bps.quantile(0.25)
        analysis['signal_bps_median'] = signal_bps.median()
        analysis['signal_bps_p75'] = signal_bps.quantile(0.75)
        analysis['signal_bps_p90'] = signal_bps.quantile(0.90)

    # Realized BPS (convert percentage return to bps: 0.23% -> 23 bps)
    if 'trade_percentage_return' in trades_df.columns:
        realized_bps = trades_df['trade_percentage_return'] * 100
        analysis['realized_bps_avg'] = realized_bps.mean()
        analysis['realized_bps_p10'] = realized_bps.quantile(0.10)
        analysis['realized_bps_p25'] = realized_bps.quantile(0.25)
        analysis['realized_bps_median'] = realized_bps.median()
        analysis['realized_bps_p75'] = realized_bps.quantile(0.75)
        analysis['realized_bps_p90'] = realized_bps.quantile(0.90)

    return analysis


def compute_signal_period_analysis(inside_periods, outside_periods, floor_bps):
    """
    Compute summary statistics for signal period analysis.

    Returns dict with:
    - Missed opportunities: outside periods with max_bps > floor
    - Capture efficiency: for inside periods with trades, how much bps left on table
    - Volatility stats
    """
    inside_df = pd.DataFrame(inside_periods) if inside_periods else pd.DataFrame()
    outside_df = pd.DataFrame(outside_periods) if outside_periods else pd.DataFrame()

    analysis = {
        # Outside period stats (missed opportunities)
        'total_outside_periods': len(outside_df),
        'outside_above_floor': 0,
        'outside_above_floor_pct': 0.0,
        # Outside missed bps: full percentile suite
        'outside_missed_avg_bps': 0.0,
        'outside_missed_p10_bps': 0.0,
        'outside_missed_p25_bps': 0.0,
        'outside_missed_median_bps': 0.0,
        'outside_missed_p75_bps': 0.0,
        'outside_missed_p90_bps': 0.0,
        'outside_missed_max_bps': 0.0,
        # Inside period stats (capture efficiency)
        'total_inside_periods': len(inside_df),
        'inside_traded': 0,
        'inside_not_traded_but_opportunity': 0,
        # Inside missed bps (left on table): full percentile suite
        'inside_missed_avg_bps': 0.0,
        'inside_missed_p10_bps': 0.0,
        'inside_missed_p25_bps': 0.0,
        'inside_missed_median_bps': 0.0,
        'inside_missed_p75_bps': 0.0,
        'inside_missed_p90_bps': 0.0,
        # Inside capture pct: full percentile suite
        'inside_capture_avg_pct': 0.0,
        'inside_capture_p10_pct': 0.0,
        'inside_capture_p25_pct': 0.0,
        'inside_capture_median_pct': 0.0,
        'inside_capture_p75_pct': 0.0,
        'inside_capture_p90_pct': 0.0,
        # Volatility stats
        'inside_avg_vol_1y_pct': 0.0,
        'outside_avg_vol_1y_pct': 0.0,
    }

    # Outside periods: missed opportunities
    if len(outside_df) > 0 and 'max_bps_diff' in outside_df.columns:
        outside_above = outside_df[outside_df['max_bps_diff'] > floor_bps]
        analysis['outside_above_floor'] = len(outside_above)
        analysis['outside_above_floor_pct'] = len(outside_above) / len(outside_df) * 100
        if len(outside_above) > 0:
            vals = outside_above['max_bps_diff']
            analysis['outside_missed_avg_bps'] = vals.mean()
            analysis['outside_missed_p10_bps'] = vals.quantile(0.10)
            analysis['outside_missed_p25_bps'] = vals.quantile(0.25)
            analysis['outside_missed_median_bps'] = vals.median()
            analysis['outside_missed_p75_bps'] = vals.quantile(0.75)
            analysis['outside_missed_p90_bps'] = vals.quantile(0.90)
            analysis['outside_missed_max_bps'] = vals.max()

    # Inside periods: capture efficiency
    if len(inside_df) > 0 and 'entry_bps_diff' in inside_df.columns:
        inside_traded = inside_df[inside_df['entry_bps_diff'] > floor_bps].copy()
        inside_not_traded = inside_df[inside_df['entry_bps_diff'] <= floor_bps]
        inside_missed_opportunity = inside_not_traded[inside_not_traded['max_bps_diff'] > floor_bps]

        analysis['inside_traded'] = len(inside_traded)
        analysis['inside_not_traded_but_opportunity'] = len(inside_missed_opportunity)

        if len(inside_traded) > 0:
            inside_traded['missed_bps'] = inside_traded['max_bps_diff'] - inside_traded['entry_bps_diff']
            inside_traded['capture_pct'] = inside_traded['entry_bps_diff'] / inside_traded['max_bps_diff'] * 100

            # Missed bps (left on table): full percentile suite
            missed = inside_traded['missed_bps']
            analysis['inside_missed_avg_bps'] = missed.mean()
            analysis['inside_missed_p10_bps'] = missed.quantile(0.10)
            analysis['inside_missed_p25_bps'] = missed.quantile(0.25)
            analysis['inside_missed_median_bps'] = missed.median()
            analysis['inside_missed_p75_bps'] = missed.quantile(0.75)
            analysis['inside_missed_p90_bps'] = missed.quantile(0.90)

            # Capture pct: full percentile suite
            capture = inside_traded['capture_pct']
            analysis['inside_capture_avg_pct'] = capture.mean()
            analysis['inside_capture_p10_pct'] = capture.quantile(0.10)
            analysis['inside_capture_p25_pct'] = capture.quantile(0.25)
            analysis['inside_capture_median_pct'] = capture.median()
            analysis['inside_capture_p75_pct'] = capture.quantile(0.75)
            analysis['inside_capture_p90_pct'] = capture.quantile(0.90)

    # Volatility stats
    if len(inside_df) > 0 and 'entry_volatility_1y_percentile' in inside_df.columns:
        valid = inside_df['entry_volatility_1y_percentile'].dropna()
        if len(valid) > 0:
            analysis['inside_avg_vol_1y_pct'] = valid.mean()

    if len(outside_df) > 0 and 'entry_volatility_1y_percentile' in outside_df.columns:
        valid = outside_df['entry_volatility_1y_percentile'].dropna()
        if len(valid) > 0:
            analysis['outside_avg_vol_1y_pct'] = valid.mean()

    return analysis


def simulate_scenario(scenario, shared_df, output_dir):
    """
    Run one simulation scenario.
    Returns a summary dictionary of the simulation results.
    """
    thread_name = threading.current_thread().name
    retry_count = 0
    max_retries = 3

    while retry_count < max_retries:
        try:
            horizon_days = scenario['horizon_days']
            upper_pct = scenario['upper_pct']
            lower_pct = scenario['lower_pct']
            floor_bps = scenario['floor_bps']

            print(f"[{thread_name}] Starting: horizon={horizon_days}d, pct={upper_pct}/{lower_pct}, floor={floor_bps}bps")

            # Create scenario subfolder
            scenario_name = f"horizon{horizon_days}_pct{upper_pct}_{lower_pct}_floor{floor_bps}"
            scenario_dir = os.path.join(output_dir, scenario_name)
            os.makedirs(scenario_dir, exist_ok=True)

            # Work with a copy of the data
            df = shared_df.copy()

            # Compute rolling percentiles with outlier removal
            df = mean_reversion.compute_rolling_percentiles_with_outlier_removal(
                df, horizon_days, upper_pct, lower_pct
            )

            # Run simulation
            trades, signals, trading_data = mean_reversion.simulate_trades(
                df, horizon_days, upper_pct, lower_pct, floor_bps
            )

            # Compute statistics
            trading_period_minutes = (df.index.max() - df.index.min()).total_seconds() / 60.0

            total_trades = len(trades)
            trading_days = trading_period_minutes / (60 * 24)
            avg_trades_per_day = total_trades / trading_days if trading_days > 0 else 0
            hit_rate = np.mean([1 if t['trade_percentage_return'] > 0 else 0 for t in trades]) * 100 if total_trades > 0 else 0
            avg_holding = np.mean([t['holding_period_minutes'] for t in trades]) if total_trades > 0 else 0
            trades_per_year = avg_trades_per_day * 365
            avg_return = np.mean([t['trade_percentage_return'] / 100 for t in trades]) if total_trades > 0 else 0
            annualized_return = avg_return * trades_per_year * 100

            stats = {
                "Total trades": total_trades,
                "Average trades per day": avg_trades_per_day,
                "Hit rate (% positive trades)": hit_rate,
                "Average holding period (minutes)": avg_holding,
                "Annualized return (%)": annualized_return
            }

            # Compute monthly APY
            monthly_apy = mean_reversion.compute_monthly_apy(trades)

            # Save results to scenario subfolder
            trades_file = os.path.join(scenario_dir, "trades.csv")
            signals_file = os.path.join(scenario_dir, "signals.csv")
            monthly_file = os.path.join(scenario_dir, "monthly.csv")
            pdf_file = os.path.join(scenario_dir, "chart.pdf")

            # Save trades
            if trades:
                trades_df = pd.DataFrame(trades)
                trades_df.to_csv(trades_file, index=False)

                with open(trades_file, 'a') as f:
                    f.write("\n\n")
                    for key, value in stats.items():
                        f.write(f"{key},{value}\n")

            # Save signals
            if signals:
                signals_df = pd.DataFrame(signals)
                signals_df.to_csv(signals_file, index=False)

            # Save monthly APY
            if monthly_apy:
                monthly_df = pd.DataFrame(list(monthly_apy.values()))
                monthly_df.sort_values(['year', 'month'], inplace=True)
                monthly_df.to_csv(monthly_file, index=False)

            # Analyze signal periods (inside/outside)
            inside_periods, outside_periods = mean_reversion.analyze_signal_periods(trading_data)

            inside_file = os.path.join(scenario_dir, "inside_signal_periods.csv")
            outside_file = os.path.join(scenario_dir, "outside_signal_periods.csv")

            if inside_periods:
                inside_df = pd.DataFrame(inside_periods)
                inside_df.to_csv(inside_file, index=False)

            if outside_periods:
                outside_df = pd.DataFrame(outside_periods)
                outside_df.to_csv(outside_file, index=False)

            # Compute signal period analysis stats
            signal_analysis = compute_signal_period_analysis(
                inside_periods, outside_periods, floor_bps
            )

            # Compute trade BPS analysis (signal vs realized)
            trade_bps_analysis = compute_trade_bps_analysis(trades)

            # Generate per-scenario markdown
            generate_scenario_markdown(scenario, stats, signal_analysis, trade_bps_analysis, scenario_dir)

            # Plot (serialized)
            class Args:
                pass
            args_ns = Args()
            args_ns.A, args_ns.B, args_ns.C = horizon_days, upper_pct, lower_pct
            args_ns.D, args_ns.E = 0, 0
            args_ns.strategy = f"percentile_{upper_pct}/{lower_pct}_floor{floor_bps}"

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

            with plot_lock:
                from utils import plot_trading_signals
                plot_trading_signals(
                    trading_data, plot_trades, pdf_file, args_ns, stats,
                    price_column='signal', y_label='Ratio (lido_price/uniswap_price)',
                    buy_price_key='buy ratio', sell_price_key='sell ratio'
                )

            placed_count = sum(1 for s in signals if s['placed'])
            print(f"[{thread_name}] Completed: horizon={horizon_days}d, pct={upper_pct}/{lower_pct}, floor={floor_bps}bps - {len(trades)} trades")

            result = {
                "horizon_days": horizon_days,
                "upper_pct": upper_pct,
                "lower_pct": lower_pct,
                "floor_bps": floor_bps,
                "total_signals": len(signals),
                "placed_trades": len(trades),
                "filtered_signals": len(signals) - len(trades),
                "Total trades": stats.get("Total trades", 0),
                "Average trades per day": stats.get("Average trades per day", 0),
                "Hit rate (% positive trades)": stats.get("Hit rate (% positive trades)", 0),
                "Average holding period (minutes)": stats.get("Average holding period (minutes)", 0),
                "Annualized return (%)": stats.get("Annualized return (%)", 0),
            }
            # Add signal period analysis
            result.update(signal_analysis)
            # Add trade BPS analysis
            result.update(trade_bps_analysis)
            return result

        except Exception as e:
            retry_count += 1
            print(f"[{thread_name}] Error: {e}. Retry {retry_count}/{max_retries} in 5s...")
            time.sleep(5)

    print(f"[{thread_name}] Failed after {max_retries} retries")
    return None


def generate_scenarios(horizon_values, percentile_pairs, floor_values):
    """Generate all scenario combinations."""
    scenarios = []
    for horizon_days in horizon_values:
        for (upper_pct, lower_pct) in percentile_pairs:
            for floor_bps in floor_values:
                scenarios.append({
                    "horizon_days": horizon_days,
                    "upper_pct": upper_pct,
                    "lower_pct": lower_pct,
                    "floor_bps": floor_bps
                })
    return scenarios


def parse_percentile_pairs(pairs_str):
    """
    Parse percentile pairs from command line.
    Format: "90/10,95/5,98/2" or "95/5"
    """
    pairs = []
    for pair in pairs_str.split(','):
        parts = pair.strip().split('/')
        if len(parts) == 2:
            upper = int(parts[0])
            lower = int(parts[1])
            pairs.append((upper, lower))
    return pairs


def parse_int_list(list_str):
    """Parse comma-separated integers."""
    return [int(x.strip()) for x in list_str.split(',')]


def run_simulations(input_file, output_dir, summary_csv, scenarios, num_threads=8, start_date=None):
    """Run all simulations in parallel."""
    os.makedirs(output_dir, exist_ok=True)

    # Load data once
    shared_df = mean_reversion.load_data(input_file, start_date)
    print(f"[Main] Loaded {len(shared_df)} records from {shared_df.index.min()} to {shared_df.index.max()}")
    print(f"[Main] Running {len(scenarios)} scenarios with {num_threads} threads")

    summary_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {
            executor.submit(simulate_scenario, s, shared_df, output_dir): s
            for s in scenarios
        }
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
                if result:
                    summary_results.append(result)
            except Exception as e:
                print(f"[Main] Exception: {e}")

    summary_df = pd.DataFrame(summary_results)
    summary_df.to_csv(summary_csv, index=False)
    print(f"[Main] Summary saved to {summary_csv}")
    return summary_df


def aggregate_monthly_results(output_dir):
    """
    Aggregate monthly results from all simulation runs.
    Creates a consolidated monthly APY report.
    """
    import glob

    monthly_files = glob.glob(os.path.join(output_dir, "*_monthly.csv"))
    all_monthly = []

    for f in monthly_files:
        try:
            df = pd.read_csv(f)
            # Extract parameters from filename
            basename = os.path.basename(f)
            # Format: simulation_horizon{X}_upper{Y}_lower{Z}_floor{W}_monthly.csv
            parts = basename.replace("simulation_", "").replace("_monthly.csv", "").split("_")
            params = {}
            for p in parts:
                if p.startswith("horizon"):
                    params['horizon_days'] = int(p[7:])
                elif p.startswith("upper"):
                    params['upper_pct'] = int(p[5:])
                elif p.startswith("lower"):
                    params['lower_pct'] = int(p[5:])
                elif p.startswith("floor"):
                    params['floor_bps'] = int(p[5:])

            df['horizon_days'] = params.get('horizon_days')
            df['upper_pct'] = params.get('upper_pct')
            df['lower_pct'] = params.get('lower_pct')
            df['floor_bps'] = params.get('floor_bps')
            all_monthly.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")

    if all_monthly:
        combined = pd.concat(all_monthly, ignore_index=True)
        combined.sort_values(['horizon_days', 'upper_pct', 'lower_pct', 'floor_bps', 'year', 'month'], inplace=True)
        monthly_summary = os.path.join(output_dir, "monthly_summary_all.csv")
        combined.to_csv(monthly_summary, index=False)
        print(f"[Main] Monthly summary saved to {monthly_summary}")
        return combined

    return None


def generate_signal_analysis_summary(summary_df, output_dir):
    """
    Generate a markdown summary of signal period analysis across all scenarios.
    """
    md = """# Signal Period Analysis Summary - All Scenarios

This report summarizes the signal period analysis across all simulation parameter combinations.

---

## Summary Table

| Horizon | Pct | Floor | Trades | Ann Ret% | Outside>Floor | Outside% |
|---------|-----|-------|--------|----------|---------------|----------|
"""

    for _, row in summary_df.iterrows():
        md += f"| {row['horizon_days']:.0f}d | {row['upper_pct']:.0f}/{row['lower_pct']:.0f} | {row['floor_bps']:.0f} | "
        md += f"{row.get('Total trades', 0):.0f} | {row.get('Annualized return (%)', 0):.1f}% | "
        md += f"{row.get('outside_above_floor', 0):.0f} | {row.get('outside_above_floor_pct', 0):.1f}% |\n"

    # Detailed percentile tables
    md += """
---

## Outside Periods: Missed Opportunities (BPS)

Distribution of max_bps_diff for outside periods that exceeded the floor threshold.

| Horizon | Pct | Floor | Count | Avg | p10 | p25 | Median | p75 | p90 | Max |
|---------|-----|-------|-------|-----|-----|-----|--------|-----|-----|-----|
"""
    for _, row in summary_df.iterrows():
        md += f"| {row['horizon_days']:.0f}d | {row['upper_pct']:.0f}/{row['lower_pct']:.0f} | {row['floor_bps']:.0f} | "
        md += f"{row.get('outside_above_floor', 0):.0f} | "
        md += f"{row.get('outside_missed_avg_bps', 0):.1f} | "
        md += f"{row.get('outside_missed_p10_bps', 0):.1f} | "
        md += f"{row.get('outside_missed_p25_bps', 0):.1f} | "
        md += f"{row.get('outside_missed_median_bps', 0):.1f} | "
        md += f"{row.get('outside_missed_p75_bps', 0):.1f} | "
        md += f"{row.get('outside_missed_p90_bps', 0):.1f} | "
        md += f"{row.get('outside_missed_max_bps', 0):.1f} |\n"

    md += """
---

## Inside Periods: BPS Left on Table

Distribution of (max_bps_diff - entry_bps_diff) for inside periods where trades were placed.

| Horizon | Pct | Floor | Traded | Avg | p10 | p25 | Median | p75 | p90 |
|---------|-----|-------|--------|-----|-----|-----|--------|-----|-----|
"""
    for _, row in summary_df.iterrows():
        md += f"| {row['horizon_days']:.0f}d | {row['upper_pct']:.0f}/{row['lower_pct']:.0f} | {row['floor_bps']:.0f} | "
        md += f"{row.get('inside_traded', 0):.0f} | "
        md += f"{row.get('inside_missed_avg_bps', 0):.2f} | "
        md += f"{row.get('inside_missed_p10_bps', 0):.2f} | "
        md += f"{row.get('inside_missed_p25_bps', 0):.2f} | "
        md += f"{row.get('inside_missed_median_bps', 0):.2f} | "
        md += f"{row.get('inside_missed_p75_bps', 0):.2f} | "
        md += f"{row.get('inside_missed_p90_bps', 0):.2f} |\n"

    md += """
---

## Trade BPS Analysis: Signal vs Realized

Comparing the signal BPS (deviation from mean at trade entry) with realized BPS (actual trade return).
Both rows represent the same set of trades.

| Horizon | Pct | Floor | Metric | Count | Avg | p10 | p25 | Median | p75 | p90 |
|---------|-----|-------|--------|-------|-----|-----|-----|--------|-----|-----|
"""
    for _, row in summary_df.iterrows():
        # Signal BPS row
        md += f"| {row['horizon_days']:.0f}d | {row['upper_pct']:.0f}/{row['lower_pct']:.0f} | {row['floor_bps']:.0f} | "
        md += f"**Signal BPS** | {row.get('trade_count', 0):.0f} | "
        md += f"{row.get('signal_bps_avg', 0):.1f} | "
        md += f"{row.get('signal_bps_p10', 0):.1f} | "
        md += f"{row.get('signal_bps_p25', 0):.1f} | "
        md += f"{row.get('signal_bps_median', 0):.1f} | "
        md += f"{row.get('signal_bps_p75', 0):.1f} | "
        md += f"{row.get('signal_bps_p90', 0):.1f} |\n"
        # Realized BPS row
        md += f"| {row['horizon_days']:.0f}d | {row['upper_pct']:.0f}/{row['lower_pct']:.0f} | {row['floor_bps']:.0f} | "
        md += f"**Realized BPS** | {row.get('trade_count', 0):.0f} | "
        md += f"{row.get('realized_bps_avg', 0):.1f} | "
        md += f"{row.get('realized_bps_p10', 0):.1f} | "
        md += f"{row.get('realized_bps_p25', 0):.1f} | "
        md += f"{row.get('realized_bps_median', 0):.1f} | "
        md += f"{row.get('realized_bps_p75', 0):.1f} | "
        md += f"{row.get('realized_bps_p90', 0):.1f} |\n"

    md += """
---

## Inside Periods: Capture Efficiency (%)

Distribution of (entry_bps_diff / max_bps_diff * 100) - how much of the max opportunity was captured at entry.

| Horizon | Pct | Floor | Traded | Avg | p10 | p25 | Median | p75 | p90 |
|---------|-----|-------|--------|-----|-----|-----|--------|-----|-----|
"""
    for _, row in summary_df.iterrows():
        md += f"| {row['horizon_days']:.0f}d | {row['upper_pct']:.0f}/{row['lower_pct']:.0f} | {row['floor_bps']:.0f} | "
        md += f"{row.get('inside_traded', 0):.0f} | "
        md += f"{row.get('inside_capture_avg_pct', 0):.1f} | "
        md += f"{row.get('inside_capture_p10_pct', 0):.1f} | "
        md += f"{row.get('inside_capture_p25_pct', 0):.1f} | "
        md += f"{row.get('inside_capture_median_pct', 0):.1f} | "
        md += f"{row.get('inside_capture_p75_pct', 0):.1f} | "
        md += f"{row.get('inside_capture_p90_pct', 0):.1f} |\n"

    md += """
---

## Column Definitions

| Column | Description |
|--------|-------------|
| **Signal BPS** | BPS deviation from rolling mean at trade entry (how far signal was from mean) |
| **Realized BPS** | Actual trade return in BPS (trade_percentage_return * 100) |
| **Outside>Floor** | # of outside signal periods with max_bps_diff > floor (missed opportunities) |
| **Outside%** | % of outside periods that had tradeable opportunities |
| **Missed BPS (p10/med/p90)** | 10th/median/90th percentile of max_bps_diff for missed outside periods |
| **Inside Traded** | # of inside signal periods where trade was placed |
| **Left on Table** | Average bps difference between entry and max during inside periods |
| **Capture%** | Average % of max opportunity captured at entry (entry_bps / max_bps) |

---

## Key Insights

### Missed Opportunities (Outside Periods)
"""

    # Calculate averages across scenarios
    avg_outside_pct = summary_df['outside_above_floor_pct'].mean()
    avg_missed_bps = summary_df['outside_missed_avg_bps'].mean()
    median_missed_bps = summary_df['outside_missed_median_bps'].mean()
    p10_missed_bps = summary_df['outside_missed_p10_bps'].mean()
    p90_missed_bps = summary_df['outside_missed_p90_bps'].mean()

    md += f"""
- On average, **{avg_outside_pct:.1f}%** of outside signal periods had max_bps > floor
- Missed opportunities distribution: **p10={p10_missed_bps:.1f}, median={median_missed_bps:.1f}, p90={p90_missed_bps:.1f} bps**
- Average missed: **{avg_missed_bps:.1f} bps** deviation from mean

### Capture Efficiency (Inside Periods)
"""

    avg_capture = summary_df['inside_capture_avg_pct'].mean()
    median_capture = summary_df['inside_capture_median_pct'].mean()
    avg_left = summary_df['inside_missed_avg_bps'].mean()
    median_left = summary_df['inside_missed_median_bps'].mean()

    md += f"""
- Capture efficiency: **avg={avg_capture:.1f}%, median={median_capture:.1f}%**
- BPS left on table: **avg={avg_left:.2f}, median={median_left:.2f} bps**

### Interpretation
"""

    if median_capture > 90:
        md += "- **Entry timing is excellent** - we're capturing most of the available opportunity\n"
    else:
        md += "- Entry timing could be improved to capture more of the available spread\n"

    if avg_outside_pct < 5:
        md += "- **Percentile filter is effective** - very few opportunities are missed\n"
    else:
        md += "- Consider adjusting percentile thresholds to capture more opportunities\n"

    md += """
---

## Files Generated Per Scenario

| File | Description |
|------|-------------|
| `*_trades.csv` | Individual trades with percentiles, bps diff, volatility |
| `*_inside_signal_periods.csv` | Periods when signal > upper or < lower percentile |
| `*_outside_signal_periods.csv` | Periods when signal is between percentile bounds |
| `*_signals.csv` | All triggered signals (placed and filtered) |
| `*_monthly.csv` | Monthly APY breakdown |
"""

    summary_file = os.path.join(output_dir, "signal_analysis_summary.md")
    with open(summary_file, 'w') as f:
        f.write(md)
    print(f"[Main] Signal analysis summary saved to {summary_file}")
    return summary_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-threaded wstETH/ETH Trading Strategy Batch Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all default parameter combinations
  python run_batch.py --input data.csv

  # Run specific percentile pairs
  python run_batch.py --input data.csv --percentiles "95/5,98/2"

  # Run specific time horizons
  python run_batch.py --input data.csv --horizons "7,14"

  # Run specific floor values
  python run_batch.py --input data.csv --floor_bps "10,15"

  # Combine all parameters
  python run_batch.py --input data.csv --percentiles "95/5" --horizons "7,14,30" --floor_bps "10,20"

  # Run with custom output directory and more threads
  python run_batch.py --input data.csv --output_dir results --num_threads 16
        """
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Path to minute-level CSV file with wstETH/ETH data")
    parser.add_argument("--output_dir", type=str, default="simulation_results",
                        help="Output directory for all results")
    parser.add_argument("--summary_csv", type=str, default=None,
                        help="Output summary CSV file (default: output_dir/simulation_summary.csv)")
    parser.add_argument("--num_threads", type=int, default=8,
                        help="Number of parallel threads")

    # Parameter selection
    parser.add_argument("--percentiles", type=str, default="90/10,95/5,98/2",
                        help="Percentile pairs upper/lower (e.g., '90/10,95/5,98/2')")
    parser.add_argument("--horizons", type=str, default="7,14,30",
                        help="Time horizons in days (e.g., '7,14,30')")
    parser.add_argument("--floor_bps", type=str, default="10,15,20",
                        help="Floor values in basis points (e.g., '10,15,20')")
    parser.add_argument("--start_date", type=str, default=None,
                        help="Start date for simulation (format: YYYY-MM-DD). Use to filter early data with quality issues.")

    args = parser.parse_args()

    # Parse parameters
    percentile_pairs = parse_percentile_pairs(args.percentiles)
    horizon_values = parse_int_list(args.horizons)
    floor_values = parse_int_list(args.floor_bps)

    print(f"Parameters:")
    print(f"  Time horizons: {horizon_values} days")
    print(f"  Percentile pairs (upper/lower): {percentile_pairs}")
    print(f"  Floor values: {floor_values} bps")

    # Generate scenarios
    scenarios = generate_scenarios(horizon_values, percentile_pairs, floor_values)
    print(f"  Total scenarios: {len(scenarios)}")

    # Set summary CSV path
    summary_csv = args.summary_csv or os.path.join(args.output_dir, "simulation_summary.csv")

    # Run simulations
    summary_df = run_simulations(args.input, args.output_dir, summary_csv, scenarios, args.num_threads, args.start_date)

    # Aggregate monthly results
    aggregate_monthly_results(args.output_dir)

    # Generate signal analysis summary
    if summary_df is not None and len(summary_df) > 0:
        generate_signal_analysis_summary(summary_df, args.output_dir)
