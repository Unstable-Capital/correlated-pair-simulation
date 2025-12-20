#!/usr/bin/env python3
"""
Run batch simulations with multiple parameter combinations in parallel.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import threading
import argparse
import concurrent.futures
import pandas as pd

from trade_strategy import mean_reversion
from utils import print_trade_statistics, plot_trading_signals

# Global lock to serialize plotting calls
plot_lock = threading.Lock()


def simulate_scenario(scenario, shared_df, plot_dir, trade_dir, mode):
    """
    Run one simulation scenario.
    Returns a summary dictionary of the simulation results.
    """
    thread_name = threading.current_thread().name
    retry_count = 0

    while True:
        try:
            print(f"[{thread_name}] Starting scenario: {scenario}")

            df = shared_df.copy()
            A, B, C, D, E = scenario['A'], scenario['B'], scenario['C'], scenario['D'], scenario['E']
            strategy = scenario['strategy']

            # Determine trading period
            trading_end = pd.Timestamp.today() - pd.Timedelta(days=E)
            trading_start = trading_end - pd.Timedelta(days=D)

            # Filter data
            df = df[(df.index >= trading_start - pd.Timedelta(days=A)) & (df.index <= trading_end)]
            print(f"[{thread_name}] Data filtered: {len(df)} records")

            # Run simulation
            trades, trading_data = mean_reversion.simulate_trades(
                df, trading_start, trading_end, A, B, C, strategy, mode
            )
            trading_period_minutes = (trading_end - trading_start).total_seconds() / 60.0
            stats = print_trade_statistics(trades, trading_period_minutes)

            # Save results
            base_name = f"trading_A{A}_B{B}_C{C}_D{D}_E{E}_{strategy}"
            plot_file = os.path.join(plot_dir, base_name + ".pdf")
            trade_file = os.path.join(trade_dir, base_name + ".csv")

            trades_df = pd.DataFrame(trades)
            trades_df.to_csv(trade_file, index=False)

            with open(trade_file, 'a') as f:
                f.write("\n\n")
                for key, value in stats.items():
                    f.write(f"{key},{value}\n")

            # Plot (serialized)
            args_ns = argparse.Namespace(A=A, B=B, C=C, D=D, E=E, strategy=strategy)
            if mode == "ratio":
                price_col, y_label = 'signal', 'Ratio (lido/uniswap)'
                buy_key, sell_key = 'buy ratio', 'sell ratio'
            else:
                price_col, y_label = 'signal', 'Price'
                buy_key, sell_key = 'buy price', 'sell price'

            with plot_lock:
                plot_trading_signals(trading_data, trades, plot_file, args_ns, stats,
                                     price_column=price_col, y_label=y_label,
                                     buy_price_key=buy_key, sell_price_key=sell_key)

            print(f"[{thread_name}] Completed: {base_name}")

            return {
                "A": A, "B": B, "C": C, "D": D, "E": E, "strategy": strategy,
                "Total trades": stats.get("Total trades", 0),
                "Average trades per day": stats.get("Average trades per day", 0),
                "Hit rate (% positive trades)": stats.get("Hit rate (% positive trades)", 0),
                "Average holding period (minutes)": stats.get("Average holding period (minutes)", 0),
                "Annualized return (%)": stats.get("Annualized return (%)", 0)
            }

        except Exception as e:
            retry_count += 1
            print(f"[{thread_name}] Error: {e}. Retry {retry_count} in 5s...")
            time.sleep(5)


def generate_scenarios(A_values, BC_pairs, D_value, E_values, strategies):
    """Generate all scenario combinations."""
    scenarios = []
    for A in A_values:
        for (B, C) in BC_pairs:
            for E in E_values:
                for strategy in strategies:
                    scenarios.append({
                        "A": A, "B": B, "C": C, "D": D_value, "E": E, "strategy": strategy
                    })
    return scenarios


# Preset configurations
PRESETS = {
    "ratio_default": {
        "mode": "ratio",
        "A_values": [7, 14, 30],
        "BC_pairs": [(95, 5), (90, 10), (85, 15)],
        "D_value": 30,
        "E_values": [0, 30, 60, 90, 120, 150],
        "strategies": ["mean", "wsteth", "both", "percentile"],
    },
    "price_default": {
        "mode": "price",
        "A_values": [7, 14, 30],
        "BC_pairs": [(95, 5), (90, 10), (85, 15)],
        "D_value": 30,
        "E_values": [0, 30, 60, 90, 120, 150],
        "strategies": ["mean", "wsteth", "both"],
    },
}


def run_simulations(input_file, mode, plot_dir, trade_dir, summary_csv,
                    scenarios, num_threads=8):
    """Run all simulations in parallel."""
    os.makedirs(plot_dir, exist_ok=True)
    os.makedirs(trade_dir, exist_ok=True)

    # Load data once
    shared_df = mean_reversion.load_data(input_file, mode)
    print(f"[Main] Loaded {len(shared_df)} records")
    print(f"[Main] Running {len(scenarios)} scenarios with {num_threads} threads")

    summary_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {
            executor.submit(simulate_scenario, s, shared_df, plot_dir, trade_dir, mode): s
            for s in scenarios
        }
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
                summary_results.append(result)
            except Exception as e:
                print(f"[Main] Exception: {e}")

    summary_df = pd.DataFrame(summary_results)
    summary_df.to_csv(summary_csv, index=False)
    print(f"[Main] Summary saved to {summary_csv}")
    return summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-threaded Trading Strategy Simulation Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run ratio-based simulations (wstETH/ETH)
  python simulation_runner.py --mode ratio --input data.csv --preset ratio_default

  # Run price-based simulations
  python simulation_runner.py --mode price --input swaps.csv --preset price_default

  # Custom run
  python simulation_runner.py --mode ratio --input data.csv --plot_dir plots --trade_dir trades
        """
    )
    parser.add_argument("--mode", type=str, choices=["ratio", "price"], required=True,
                        help="Trading mode")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to minute-level CSV file")
    parser.add_argument("--plot_dir", type=str, default="plots",
                        help="Output directory for plots")
    parser.add_argument("--trade_dir", type=str, default="trades",
                        help="Output directory for trade CSVs")
    parser.add_argument("--summary_csv", type=str, default="simulation_summary.csv",
                        help="Output summary CSV file")
    parser.add_argument("--num_threads", type=int, default=8,
                        help="Number of threads")
    parser.add_argument("--preset", type=str, choices=list(PRESETS.keys()),
                        help="Use a preset configuration")
    args = parser.parse_args()

    # Get preset or use defaults
    preset_name = args.preset or (f"{args.mode}_default")
    preset = PRESETS.get(preset_name, PRESETS[f"{args.mode}_default"])

    scenarios = generate_scenarios(
        preset["A_values"], preset["BC_pairs"], preset["D_value"],
        preset["E_values"], preset["strategies"]
    )

    run_simulations(args.input, args.mode, args.plot_dir, args.trade_dir,
                    args.summary_csv, scenarios, args.num_threads)
