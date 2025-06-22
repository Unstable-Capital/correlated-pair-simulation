#!/usr/bin/env python3
import argparse
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from datetime import timedelta
from scipy.stats import norm

def load_data(file_path):
    """
    Load minute-level CSV, convert the timestamp to datetime,
    sort the data, set the index, and compute the ratio.
    """
    df = pd.read_csv(file_path)
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    df.sort_values('datetime', inplace=True)
    df.set_index('datetime', inplace=True)
    df['ratio'] = df['lido_price'] / df['uniswap_price']
    return df

def simulate_trades(df, trading_start, trading_end, A, B, C, strategy):
    """
    Simulate trades over the trading period [trading_start, trading_end] using one of three strategies.
    This improved version computes rolling statistics (mean and std) over a time window of A days,
    avoiding repeated DataFrame slicing.
    """
    df = df.copy()

    # Compute rolling mean and std for the 'ratio' column using a time-based window.
    if strategy != "percentile":
        df['mu']    = df['ratio'].rolling(f"{A}D").mean()
        df['sigma'] = df['ratio'].rolling(f"{A}D").std()
    # Pre-compute rolling percentiles for the "percentile" strategy
    else:
        df['upper_pct'] = df['ratio'].rolling(f"{A}D").quantile(B / 100.0)
        df['lower_pct'] = df['ratio'].rolling(f"{A}D").quantile(C / 100.0)

    trading_data = df.loc[trading_start:trading_end].copy()
    trades = []
    position = None  # either 'long_wsteth' or 'long_eth'
    entry_time = None
    entry_ratio = None
    entry_uniswap_price = None
    entry_lido_price = None

    for current_time, row in trading_data.iterrows():
        if strategy != "percentile":
            mu = row['mu']
            sigma = row['sigma']
            if pd.isna(mu) or pd.isna(sigma) or sigma == 0:
                continue
            # Compute thresholds using the normal percent point function.
            threshold_high = norm.ppf(B / 100.0, loc=mu, scale=sigma)
            threshold_low = norm.ppf(C / 100.0, loc=mu, scale=sigma)
        else:
            if pd.isna(row['upper_pct']) or pd.isna(row['lower_pct']):
                continue
            threshold_high = row['upper_pct']
            threshold_low = row['lower_pct']
        
        current_ratio = row['ratio']

        # Entry signals.
        if position is None:
            if strategy in ["mean", "both", "percentile"]:
                if current_ratio > threshold_high:
                    position = 'long_wsteth'
                    entry_time = current_time
                    entry_ratio = current_ratio
                    entry_uniswap_price = row['uniswap_price']
                    entry_lido_price = row['lido_price']
                elif current_ratio < threshold_low:
                    position = 'long_eth'
                    entry_time = current_time
                    entry_ratio = current_ratio
                    entry_uniswap_price = row['uniswap_price']
                    entry_lido_price = row['lido_price']
            elif strategy == "wsteth":
                if current_ratio > threshold_high:
                    position = 'long_wsteth'
                    entry_time = current_time
                    entry_ratio = current_ratio
                    entry_uniswap_price = row['uniswap_price']
                    entry_lido_price = row['lido_price']
        else:
            # Exit signals.
            if strategy in ["mean", "percentile"]:
                if position == 'long_wsteth' and current_ratio <= mu:
                    exit_time = current_time
                    exit_ratio = current_ratio
                    exit_uniswap_price = row['uniswap_price']
                    exit_lido_price = row['lido_price']
                    ret = (entry_ratio - exit_ratio) / entry_ratio
                    holding = (exit_time - entry_time).total_seconds() / 60.0
                    trades.append({
                        'buy time': entry_time,
                        'sell time': exit_time,
                        'holding period': holding,
                        'buy ratio': entry_ratio,
                        'sell ratio': exit_ratio,
                        'trade percentage return': ret * 100,
                        'buy uniswap price': entry_uniswap_price,
                        'buy lido price': entry_lido_price,
                        'sell uniswap price': exit_uniswap_price,
                        'sell lido price': exit_lido_price,
                        'trade_type': position,
                        'strategy': strategy
                    })
                    position = None
                elif position == 'long_eth' and current_ratio >= mu:
                    exit_time = current_time
                    exit_ratio = current_ratio
                    exit_uniswap_price = row['uniswap_price']
                    exit_lido_price = row['lido_price']
                    ret = (exit_ratio - entry_ratio) / entry_ratio
                    holding = (exit_time - entry_time).total_seconds() / 60.0
                    trades.append({
                        'buy time': entry_time,
                        'sell time': exit_time,
                        'holding period': holding,
                        'buy ratio': entry_ratio,
                        'sell ratio': exit_ratio,
                        'trade percentage return': ret * 100,
                        'buy uniswap price': entry_uniswap_price,
                        'buy lido price': entry_lido_price,
                        'sell uniswap price': exit_uniswap_price,
                        'sell lido price': exit_lido_price,
                        'trade_type': position,
                        'strategy': strategy
                    })
                    position = None
            elif strategy == "wsteth":
                if position == 'long_wsteth' and current_ratio < threshold_low:
                    exit_time = current_time
                    exit_ratio = current_ratio
                    exit_uniswap_price = row['uniswap_price']
                    exit_lido_price = row['lido_price']
                    ret = (entry_ratio - exit_ratio) / entry_ratio
                    holding = (exit_time - entry_time).total_seconds() / 60.0
                    trades.append({
                        'buy time': entry_time,
                        'sell time': exit_time,
                        'holding period': holding,
                        'buy ratio': entry_ratio,
                        'sell ratio': exit_ratio,
                        'trade percentage return': ret * 100,
                        'buy uniswap price': entry_uniswap_price,
                        'buy lido price': entry_lido_price,
                        'sell uniswap price': exit_uniswap_price,
                        'sell lido price': exit_lido_price,
                        'trade_type': position,
                        'strategy': strategy
                    })
                    position = None
            elif strategy == "both":
                if position == 'long_wsteth' and current_ratio < threshold_low:
                    exit_time = current_time
                    exit_ratio = current_ratio
                    exit_uniswap_price = row['uniswap_price']
                    exit_lido_price = row['lido_price']
                    ret = (entry_ratio - exit_ratio) / entry_ratio
                    holding = (exit_time - entry_time).total_seconds() / 60.0
                    trades.append({
                        'buy time': entry_time,
                        'sell time': exit_time,
                        'holding period': holding,
                        'buy ratio': entry_ratio,
                        'sell ratio': exit_ratio,
                        'trade percentage return': ret * 100,
                        'buy uniswap price': entry_uniswap_price,
                        'buy lido price': entry_lido_price,
                        'sell uniswap price': exit_uniswap_price,
                        'sell lido price': exit_lido_price,
                        'trade_type': position,
                        'strategy': strategy
                    })
                    position = None
                elif position == 'long_eth' and current_ratio > threshold_high:
                    exit_time = current_time
                    exit_ratio = current_ratio
                    exit_uniswap_price = row['uniswap_price']
                    exit_lido_price = row['lido_price']
                    ret = (exit_ratio - entry_ratio) / entry_ratio
                    holding = (exit_time - entry_time).total_seconds() / 60.0
                    trades.append({
                        'buy time': entry_time,
                        'sell time': exit_time,
                        'holding period': holding,
                        'buy ratio': entry_ratio,
                        'sell ratio': exit_ratio,
                        'trade percentage return': ret * 100,
                        'buy uniswap price': entry_uniswap_price,
                        'buy lido price': entry_lido_price,
                        'sell uniswap price': exit_uniswap_price,
                        'sell lido price': exit_lido_price,
                        'trade_type': position,
                        'strategy': strategy
                    })
                    position = None
    return trades, trading_data

def print_trade_statistics(trades, trading_period_minutes):
    total_trades = len(trades)
    trading_days = trading_period_minutes / (60 * 24)
    avg_trades_per_day = total_trades / trading_days if trading_days > 0 else 0
    hit_rate = np.mean([1 if t['trade percentage return'] > 0 else 0 for t in trades]) * 100 if total_trades > 0 else 0
    avg_holding = np.mean([t['holding period'] for t in trades]) if total_trades > 0 else 0
    trades_per_year = avg_trades_per_day * 365
    avg_return = np.mean([t['trade percentage return'] / 100 for t in trades]) if total_trades > 0 else 0
    annualized_return = avg_return * trades_per_year
    stats = {
        "Total trades": total_trades,
        "Average trades per day": avg_trades_per_day,
        "Hit rate (% positive trades)": hit_rate,
        "Average holding period (minutes)": avg_holding,
        "Annualized return (%)": annualized_return * 100
    }
    for key, value in stats.items():
        print(f"{key}: {value}")
    return stats

def plot_trading_signals(trading_data, trades, output_file, args, stats):
    """
    Create a line plot of the ratio with buy (green) and sell (red) markers.
    Saves the figure to the specified output file.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(trading_data.index, trading_data['ratio'], label='Ratio (lido/uniswap)')
    for i, trade in enumerate(trades):
        plt.plot(trade['buy time'], trade['buy ratio'], 'go', label='Buy Signal' if i == 0 else "")
        plt.plot(trade['sell time'], trade['sell ratio'], 'ro', label='Sell Signal' if i == 0 else "")
    plt.xlabel('Time')
    plt.ylabel('Ratio (lido_price/uniswap_price)')
    title = (f"Trading Signals (Strategy: {args.strategy}): A={args.A} days, B={args.B}th percentile, "
             f"C={args.C}th percentile, D={args.D} days, E={args.E} day offset\n"
             f"Period: {trading_data.index.min()} to {trading_data.index.max()}")
    plt.title(title)
    plt.legend()
    stats_str = "\n".join([f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}" 
                            for k, v in stats.items()])
    plt.text(0.01, 0.01, stats_str, transform=plt.gca().transAxes, fontsize=6,
             verticalalignment='bottom', bbox=dict(facecolor='white', alpha=0.5))
    plt.tight_layout()
    plt.savefig(output_file, format='pdf')
    plt.close()

def main():
    parser = argparse.ArgumentParser(
        description="Minute-level Trading Strategy Simulation Based on Normal Distribution"
    )
    parser.add_argument("--input", type=str, default="minute_level_wsteth_eth_lido_uniswap.csv",
                        help="Path to minute-level CSV file")
    parser.add_argument("--A", type=int, default=7,
                        help="Historical period in days to fit the Normal distribution")
    parser.add_argument("--B", type=float, default=95,
                        help="Upper percentile threshold (e.g., 95)")
    parser.add_argument("--C", type=float, default=5,
                        help="Lower percentile threshold (e.g., 5)")
    parser.add_argument("--D", type=int, default=14,
                        help="Trading period in days over which to simulate the strategy")
    parser.add_argument("--E", type=int, default=0,
                        help="Offset days before today as simulation stop date (stop date = today - E)")
    parser.add_argument("--strategy", type=str, default="mean", choices=["mean", "wsteth", "both"],
                        help="Trading strategy to simulate: 'mean', 'wsteth', 'both', 'percentile'.")
    args = parser.parse_args()

    df = load_data(args.input)
    trading_end = pd.Timestamp.today() - pd.Timedelta(days=args.E)
    trading_start = trading_end - pd.Timedelta(days=args.D)
    df = df[(df.index >= trading_start - pd.Timedelta(days=args.A)) & (df.index <= trading_end)]
    
    trades, trading_data = simulate_trades(df, trading_start, trading_end, args.A, args.B, args.C, args.strategy)
    
    base_name = (f"minute_trading_signals_normal_A{args.A}_B{args.B}_C{args.C}_"
                 f"D{args.D}_E{args.E}_strategy_{args.strategy}")
    pdf_file = base_name + ".pdf"
    csv_file = base_name + ".csv"
    
    trades_df = pd.DataFrame(trades)
    trades_df.to_csv(csv_file, index=False)
    print("Trades dataset:")
    print(trades_df)
    
    trading_period_minutes = (trading_end - trading_start).total_seconds() / 60.0
    stats = print_trade_statistics(trades, trading_period_minutes)
    
    with open(csv_file, 'a') as f:
        f.write("\n\n")
        for key, value in stats.items():
            f.write(f"{key},{value}\n")
    
    plot_trading_signals(trading_data, trades, pdf_file, args, stats)

if __name__ == "__main__":
    main()
