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
            avg_holding = np.mean([t['holding_period'] for t in trades]) if total_trades > 0 else 0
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

            # Save results
            base_name = f"simulation_horizon{horizon_days}_upper{upper_pct}_lower{lower_pct}_floor{floor_bps}"
            trades_file = os.path.join(output_dir, base_name + "_trades.csv")
            signals_file = os.path.join(output_dir, base_name + "_signals.csv")
            monthly_file = os.path.join(output_dir, base_name + "_monthly.csv")
            pdf_file = os.path.join(output_dir, base_name + ".pdf")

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
                    'holding period': t['holding_period']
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

            return {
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
                "Annualized return (%)": stats.get("Annualized return (%)", 0)
            }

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


def run_simulations(input_file, output_dir, summary_csv, scenarios, num_threads=8):
    """Run all simulations in parallel."""
    os.makedirs(output_dir, exist_ok=True)

    # Load data once
    shared_df = mean_reversion.load_data(input_file)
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
    run_simulations(args.input, args.output_dir, summary_csv, scenarios, args.num_threads)

    # Aggregate monthly results
    aggregate_monthly_results(args.output_dir)
