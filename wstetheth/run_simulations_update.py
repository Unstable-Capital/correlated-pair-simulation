#!/usr/bin/env python3
import os
import time
import threading
import argparse
import concurrent.futures
import pandas as pd
from datetime import timedelta
from normal_trading_multi_strategy_update import load_data, simulate_trades, print_trade_statistics, plot_trading_signals

# Global lock to serialize plotting calls.
plot_lock = threading.Lock()

def simulate_scenario(scenario, shared_df, plot_dir, trade_dir):
    """
    Run one simulation scenario using parameters in `scenario`. 
    If an error occurs, the thread prints a debug message, sleeps 5 seconds, and retries.
    Returns a summary dictionary of the simulation results.
    """
    thread_name = threading.current_thread().name
    retry_count = 0
    while True:
        try:
            print(f"[{thread_name}] Starting scenario: {scenario}")
            
            # Use a copy of the shared DataFrame.
            df = shared_df.copy()
            
            A = scenario['A']
            B = scenario['B']
            C = scenario['C']
            D = scenario['D']
            E = scenario['E']
            strategy = scenario['strategy']
            print(f"[{thread_name}] Parameters: A={A}, B={B}, C={C}, D={D}, E={E}, strategy={strategy}")
            
            # Determine trading period: trading_end = today - E days, trading_start = trading_end - D days.
            trading_end = pd.Timestamp.today() - pd.Timedelta(days=E)
            trading_start = trading_end - pd.Timedelta(days=D)
            print(f"[{thread_name}] Trading period: {trading_start} to {trading_end}")
            
            # Filter data for the required historical period.
            df = df[(df.index >= trading_start - pd.Timedelta(days=A)) & (df.index <= trading_end)]
            print(f"[{thread_name}] Data filtered: {len(df)} records remain")
            
            trades, trading_data = simulate_trades(df, trading_start, trading_end, A, B, C, strategy)
            trading_period_minutes = (trading_end - trading_start).total_seconds() / 60.0
            stats = print_trade_statistics(trades, trading_period_minutes)
            
            base_name = f"minute_trading_signals_normal_A{A}_B{B}_C{C}_D{D}_E{E}_strategy_{strategy}"
            plot_file = os.path.join(plot_dir, base_name + ".pdf")
            trade_file = os.path.join(trade_dir, base_name + ".csv")
            
            # Save the trades dataset to CSV.
            trades_df = pd.DataFrame(trades)
            trades_df.to_csv(trade_file, index=False)
            print(f"[{thread_name}] Trades CSV saved: {trade_file}")
            
            # Append statistics to the CSV.
            with open(trade_file, 'a') as f:
                f.write("\n\n")
                for key, value in stats.items():
                    f.write(f"{key},{value}\n")
            print(f"[{thread_name}] Appended stats to trades CSV")
            
            args_namespace = argparse.Namespace(A=A, B=B, C=C, D=D, E=E, strategy=strategy)
            # Serialize plotting using the global lock.
            with plot_lock:
                plot_trading_signals(trading_data, trades, plot_file, args_namespace, stats)
            print(f"[{thread_name}] Plot saved: {plot_file}")
            
            summary = {
                "A": A,
                "B": B,
                "C": C,
                "D": D,
                "E": E,
                "strategy": strategy,
                "Total trades": stats.get("Total trades", 0),
                "Average trades per day": stats.get("Average trades per day", 0),
                "Hit rate (% positive trades)": stats.get("Hit rate (% positive trades)", 0),
                "Average holding period (minutes)": stats.get("Average holding period (minutes)", 0),
                "Annualized return (%)": stats.get("Annualized return (%)", 0)
            }
            print(f"[{thread_name}] Finished scenario: {scenario}")
            return summary
        except Exception as e:
            retry_count += 1
            print(f"[{thread_name}] Error in scenario {scenario}: {e}. Retrying in 5 seconds... (Retry count: {retry_count})")
            time.sleep(5)

def main():
    parser = argparse.ArgumentParser(
        description="Multi-threaded Simulation for Multiple Trading Scenarios"
    )
    parser.add_argument("--input", type=str, default="minute_level_wsteth_eth_lido_uniswap_base.csv",
                        help="Path to minute-level CSV file")
    parser.add_argument("--plot_dir", type=str, default="plots_base",
                        help="Output directory for plots")
    parser.add_argument("--trade_dir", type=str, default="trades_base",
                        help="Output directory for trade CSV files")
    parser.add_argument("--summary_csv", type=str, default="simulation_summary_base.csv",
                        help="Output CSV file for simulation summary")
    parser.add_argument("--num_threads", type=int, default=8,
                        help="Number of threads to use (default 8)")
    args = parser.parse_args()
    
    os.makedirs(args.plot_dir, exist_ok=True)
    os.makedirs(args.trade_dir, exist_ok=True)
    
    # Load the CSV data once.
    shared_df = load_data(args.input)
    
    # # Define 81 scenarios. (already run for mainnet)
    # A_values = [7, 14, 30]
    # BC_pairs = [(95, 5), (90, 10), (85, 15)]
    # D_value = 30  # fixed trading period
    # E_values = [0, 30, 60]
    # strategies = ["mean", "wsteth", "both"]

    # # another 81 scenarios. (already run for mainnet)
    # A_values = [7, 14, 30]
    # BC_pairs = [(95, 5), (90, 10), (85, 15)]
    # D_value = 30  # fixed trading period
    # E_values = [90, 120, 150]
    # strategies = ["mean", "wsteth", "both"]

    # 162 scenarios. (already run for base)
    A_values = [7, 14, 30]
    BC_pairs = [(95, 5), (90, 10), (85, 15)]
    D_value = 30  # fixed trading period
    E_values = [0, 30, 60, 90, 120, 150]
    strategies = ["mean", "wsteth", "both", "percentile"]
    
    scenarios = []
    for A in A_values:
        for (B, C) in BC_pairs:
            for E in E_values:
                for strategy in strategies:
                    scenario = {
                        "A": A,
                        "B": B,
                        "C": C,
                        "D": D_value,
                        "E": E,
                        "strategy": strategy
                    }
                    scenarios.append(scenario)
    
    print(f"[Main] Total scenarios to run: {len(scenarios)}")
    
    summary_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_threads) as executor:
        future_to_scenario = {
            executor.submit(simulate_scenario, scenario, shared_df, args.plot_dir, args.trade_dir): scenario 
            for scenario in scenarios
        }
        for future in concurrent.futures.as_completed(future_to_scenario):
            scenario = future_to_scenario[future]
            try:
                result = future.result()
                summary_results.append(result)
                print(f"[Main] Scenario completed: {scenario}")
            except Exception as exc:
                print(f"[Main] Scenario {scenario} generated an exception: {exc}")
    
    summary_df = pd.DataFrame(summary_results)
    summary_df.to_csv(args.summary_csv, index=False)
    print(f"[Main] Simulation summary written to {args.summary_csv}")

if __name__ == "__main__":
    main()
