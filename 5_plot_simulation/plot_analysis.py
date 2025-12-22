#!/usr/bin/env python3
"""
Data visualization utilities for trading simulation analysis.
Supports line charts, histograms, ratio analysis, and simulation result analysis.
"""
import argparse
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import timedelta


def load_data(file_path):
    """Load minute-level CSV data."""
    df = pd.read_csv(file_path)
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    df.set_index('datetime', inplace=True)
    return df


def plot_ratio_line(df, days=7, lookback_offset=0, output=None, show=False):
    """
    Plot lido/uniswap ratio over time.

    Args:
        df: DataFrame with lido_price and uniswap_price columns
        days: Number of days to show
        lookback_offset: Days before latest date to end the plot
        output: Output file path (PDF)
        show: Whether to display the plot
    """
    df = df.copy()
    df['ratio'] = df['lido_price'] / df['uniswap_price']

    end_date = df.index.max() - pd.DateOffset(days=lookback_offset)
    start_date = end_date - pd.DateOffset(days=days)
    df_filtered = df.loc[start_date:end_date]

    plt.figure(figsize=(12, 6))
    plt.plot(df_filtered.index, df_filtered['ratio'], linestyle='-', linewidth=0.5)
    plt.xlabel('Time')
    plt.ylabel('Ratio (lido_price / uniswap_price)')
    plt.title(f'Lido/Uniswap Price Ratio ({days} days)')
    plt.xticks(rotation=45)
    plt.tight_layout()

    if output:
        plt.savefig(output, format='pdf')
        print(f"Saved to {output}")
    if show:
        plt.show()
    plt.close()


def plot_ratio_histogram(df, days=7, lookback_offset=0, bins=100, output=None, show=False):
    """
    Plot histogram of lido/uniswap ratio.
    """
    df = df.copy()
    df['ratio'] = df['lido_price'] / df['uniswap_price']

    end_date = df.index.max() - pd.DateOffset(days=lookback_offset)
    start_date = end_date - pd.DateOffset(days=days)
    df_filtered = df.loc[start_date:end_date]

    plt.figure(figsize=(12, 6))
    plt.hist(df_filtered['ratio'].dropna(), bins=bins, edgecolor='black')
    plt.xlabel('Ratio (lido_price / uniswap_price)')
    plt.ylabel('Frequency')
    plt.title(f'Distribution of Lido/Uniswap Ratio ({days} days)')
    plt.tight_layout()

    if output:
        plt.savefig(output, format='pdf')
        print(f"Saved to {output}")
    if show:
        plt.show()
    plt.close()


def plot_price_comparison(df, days=7, lookback_offset=0, output=None, show=False):
    """
    Plot lido and uniswap prices on the same chart.
    """
    end_date = df.index.max() - pd.DateOffset(days=lookback_offset)
    start_date = end_date - pd.DateOffset(days=days)
    df_filtered = df.loc[start_date:end_date]

    fig, ax1 = plt.subplots(figsize=(12, 6))

    ax1.plot(df_filtered.index, df_filtered['lido_price'], 'b-', label='Lido Price', linewidth=0.5)
    ax1.plot(df_filtered.index, df_filtered['uniswap_price'], 'r-', label='Uniswap Price', linewidth=0.5)
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Price')
    ax1.legend(loc='upper left')
    ax1.tick_params(axis='x', rotation=45)

    plt.title(f'Lido vs Uniswap Price ({days} days)')
    plt.tight_layout()

    if output:
        plt.savefig(output, format='pdf')
        print(f"Saved to {output}")
    if show:
        plt.show()
    plt.close()


def plot_annualized_return(df, days=7, lookback_offset=0, output=None, show=False):
    """
    Plot annualized return based on ratio: ((lido/uniswap)^52 - 1) * 100
    """
    df = df.copy()
    df['ratio'] = df['lido_price'] / df['uniswap_price']
    df['annualized_return'] = ((df['ratio'] ** 52) - 1) * 100

    end_date = df.index.max() - pd.DateOffset(days=lookback_offset)
    start_date = end_date - pd.DateOffset(days=days)
    df_filtered = df.loc[start_date:end_date]

    plt.figure(figsize=(12, 6))
    plt.plot(df_filtered.index, df_filtered['annualized_return'], linestyle='-', linewidth=0.5)
    plt.xlabel('Time')
    plt.ylabel('Annualized Return (%)')
    plt.title(f'Annualized Return from Ratio ((lido/uniswap)^52 - 1) * 100 ({days} days)')
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    plt.xticks(rotation=45)
    plt.tight_layout()

    if output:
        plt.savefig(output, format='pdf')
        print(f"Saved to {output}")
    if show:
        plt.show()
    plt.close()


# ============================================================================
# Simulation Results Analysis
# ============================================================================

def load_simulation_summary(summary_file):
    """Load simulation summary CSV."""
    return pd.read_csv(summary_file)


def load_monthly_summary(monthly_file):
    """Load monthly summary CSV."""
    df = pd.read_csv(monthly_file)
    df['date'] = pd.to_datetime(df[['year', 'month']].assign(day=1))
    return df


def plot_summary_heatmap(summary_df, metric='Annualized return (%)', output=None, show=False):
    """
    Create a heatmap of simulation results by parameter combinations.

    Args:
        summary_df: DataFrame with simulation summary
        metric: Which metric to visualize
        output: Output file path
        show: Whether to display
    """
    # Create a pivot table for the heatmap
    # Combine percentile pairs and floor for one axis, horizon for another
    summary_df = summary_df.copy()
    summary_df['config'] = summary_df.apply(
        lambda r: f"{r['upper_pct']}/{r['lower_pct']} floor{r['floor_bps']}",
        axis=1
    )

    pivot = summary_df.pivot_table(
        values=metric,
        index='config',
        columns='horizon_days',
        aggfunc='mean'
    )

    plt.figure(figsize=(10, 8))
    im = plt.imshow(pivot.values, cmap='RdYlGn', aspect='auto')
    plt.colorbar(im, label=metric)

    plt.xticks(range(len(pivot.columns)), [f'{c}d' for c in pivot.columns])
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xlabel('Time Horizon (days)')
    plt.ylabel('Configuration (percentile pair / floor)')
    plt.title(f'Simulation Results: {metric}')

    # Add value annotations
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                plt.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=8)

    plt.tight_layout()

    if output:
        plt.savefig(output, format='pdf')
        print(f"Saved heatmap to {output}")
    if show:
        plt.show()
    plt.close()


def plot_signals_vs_trades(summary_df, output=None, show=False):
    """
    Bar chart comparing total signals vs placed trades across configurations.
    """
    summary_df = summary_df.copy()
    summary_df['config'] = summary_df.apply(
        lambda r: f"h{r['horizon_days']}_{r['upper_pct']}/{r['lower_pct']}_f{r['floor_bps']}",
        axis=1
    )

    x = range(len(summary_df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar([i - width/2 for i in x], summary_df['total_signals'], width, label='Total Signals', color='steelblue')
    bars2 = ax.bar([i + width/2 for i in x], summary_df['placed_trades'], width, label='Placed Trades', color='seagreen')

    ax.set_xlabel('Configuration')
    ax.set_ylabel('Count')
    ax.set_title('Trade Signals vs Placed Trades by Configuration')
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df['config'], rotation=45, ha='right', fontsize=8)
    ax.legend()

    plt.tight_layout()

    if output:
        plt.savefig(output, format='pdf')
        print(f"Saved signals vs trades chart to {output}")
    if show:
        plt.show()
    plt.close()


def plot_monthly_apy(monthly_df, horizon=None, upper_pct=None, lower_pct=None, floor_bps=None,
                     output=None, show=False):
    """
    Plot monthly APY over time for a specific configuration.

    Args:
        monthly_df: DataFrame with monthly summary data
        horizon, upper_pct, lower_pct, floor_bps: Filter parameters (None = all)
        output: Output file path
        show: Whether to display
    """
    df = monthly_df.copy()

    # Apply filters
    if horizon is not None:
        df = df[df['horizon_days'] == horizon]
    if upper_pct is not None:
        df = df[df['upper_pct'] == upper_pct]
    if lower_pct is not None:
        df = df[df['lower_pct'] == lower_pct]
    if floor_bps is not None:
        df = df[df['floor_bps'] == floor_bps]

    if len(df) == 0:
        print("No data matching filters")
        return

    # Group by configuration for plotting
    df['config'] = df.apply(
        lambda r: f"h{r['horizon_days']}_{r['upper_pct']}/{r['lower_pct']}_f{r['floor_bps']}",
        axis=1
    )

    plt.figure(figsize=(14, 6))

    for config in df['config'].unique():
        config_df = df[df['config'] == config].sort_values('date')
        plt.plot(config_df['date'], config_df['annualized_return_pct'],
                 marker='o', label=config, linewidth=1, markersize=3)

    plt.xlabel('Month')
    plt.ylabel('Annualized Return (%)')
    plt.title('Monthly Annualized Return by Configuration')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    plt.xticks(rotation=45)
    plt.tight_layout()

    if output:
        plt.savefig(output, format='pdf')
        print(f"Saved monthly APY chart to {output}")
    if show:
        plt.show()
    plt.close()


def plot_monthly_hit_rate(monthly_df, horizon=None, upper_pct=None, lower_pct=None, floor_bps=None,
                          output=None, show=False):
    """
    Plot monthly hit rate over time.
    """
    df = monthly_df.copy()

    # Apply filters
    if horizon is not None:
        df = df[df['horizon_days'] == horizon]
    if upper_pct is not None:
        df = df[df['upper_pct'] == upper_pct]
    if lower_pct is not None:
        df = df[df['lower_pct'] == lower_pct]
    if floor_bps is not None:
        df = df[df['floor_bps'] == floor_bps]

    if len(df) == 0:
        print("No data matching filters")
        return

    df['config'] = df.apply(
        lambda r: f"h{r['horizon_days']}_{r['upper_pct']}/{r['lower_pct']}_f{r['floor_bps']}",
        axis=1
    )

    plt.figure(figsize=(14, 6))

    for config in df['config'].unique():
        config_df = df[df['config'] == config].sort_values('date')
        plt.plot(config_df['date'], config_df['hit_rate'],
                 marker='o', label=config, linewidth=1, markersize=3)

    plt.xlabel('Month')
    plt.ylabel('Hit Rate (%)')
    plt.title('Monthly Hit Rate by Configuration')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.axhline(y=50, color='r', linestyle='--', alpha=0.5, label='50% baseline')
    plt.xticks(rotation=45)
    plt.tight_layout()

    if output:
        plt.savefig(output, format='pdf')
        print(f"Saved monthly hit rate chart to {output}")
    if show:
        plt.show()
    plt.close()


def plot_trades_per_month(monthly_df, horizon=None, upper_pct=None, lower_pct=None, floor_bps=None,
                          output=None, show=False):
    """
    Plot number of trades per month.
    """
    df = monthly_df.copy()

    # Apply filters
    if horizon is not None:
        df = df[df['horizon_days'] == horizon]
    if upper_pct is not None:
        df = df[df['upper_pct'] == upper_pct]
    if lower_pct is not None:
        df = df[df['lower_pct'] == lower_pct]
    if floor_bps is not None:
        df = df[df['floor_bps'] == floor_bps]

    if len(df) == 0:
        print("No data matching filters")
        return

    df['config'] = df.apply(
        lambda r: f"h{r['horizon_days']}_{r['upper_pct']}/{r['lower_pct']}_f{r['floor_bps']}",
        axis=1
    )

    plt.figure(figsize=(14, 6))

    for config in df['config'].unique():
        config_df = df[df['config'] == config].sort_values('date')
        plt.bar(config_df['date'], config_df['num_trades'],
                alpha=0.7, label=config, width=20)

    plt.xlabel('Month')
    plt.ylabel('Number of Trades')
    plt.title('Trades per Month by Configuration')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.xticks(rotation=45)
    plt.tight_layout()

    if output:
        plt.savefig(output, format='pdf')
        print(f"Saved trades per month chart to {output}")
    if show:
        plt.show()
    plt.close()


def plot_parameter_comparison(summary_df, output=None, show=False):
    """
    Create subplots comparing performance across different parameters.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # By horizon
    horizon_stats = summary_df.groupby('horizon_days').agg({
        'Annualized return (%)': 'mean',
        'Hit rate (% positive trades)': 'mean',
        'placed_trades': 'sum'
    }).reset_index()

    axes[0].bar(horizon_stats['horizon_days'].astype(str), horizon_stats['Annualized return (%)'], color='steelblue')
    axes[0].set_xlabel('Horizon (days)')
    axes[0].set_ylabel('Avg Annualized Return (%)')
    axes[0].set_title('By Time Horizon')
    axes[0].axhline(y=0, color='r', linestyle='--', alpha=0.5)

    # By percentile pair
    summary_df['pct_pair'] = summary_df['upper_pct'].astype(str) + '/' + summary_df['lower_pct'].astype(str)
    pct_stats = summary_df.groupby('pct_pair').agg({
        'Annualized return (%)': 'mean',
        'Hit rate (% positive trades)': 'mean',
        'placed_trades': 'sum'
    }).reset_index()

    axes[1].bar(pct_stats['pct_pair'], pct_stats['Annualized return (%)'], color='seagreen')
    axes[1].set_xlabel('Percentile Pair')
    axes[1].set_ylabel('Avg Annualized Return (%)')
    axes[1].set_title('By Percentile Pair')
    axes[1].axhline(y=0, color='r', linestyle='--', alpha=0.5)

    # By floor
    floor_stats = summary_df.groupby('floor_bps').agg({
        'Annualized return (%)': 'mean',
        'Hit rate (% positive trades)': 'mean',
        'placed_trades': 'sum'
    }).reset_index()

    axes[2].bar(floor_stats['floor_bps'].astype(str), floor_stats['Annualized return (%)'], color='coral')
    axes[2].set_xlabel('Floor (bps)')
    axes[2].set_ylabel('Avg Annualized Return (%)')
    axes[2].set_title('By Floor BPS')
    axes[2].axhline(y=0, color='r', linestyle='--', alpha=0.5)

    plt.suptitle('Performance Comparison by Parameter', fontsize=14)
    plt.tight_layout()

    if output:
        plt.savefig(output, format='pdf')
        print(f"Saved parameter comparison to {output}")
    if show:
        plt.show()
    plt.close()


def generate_all_analysis_plots(results_dir, output_dir=None):
    """
    Generate all analysis plots from simulation results directory.

    Args:
        results_dir: Directory containing simulation results
        output_dir: Output directory for plots (default: results_dir/analysis_plots)
    """
    if output_dir is None:
        output_dir = os.path.join(results_dir, "analysis_plots")
    os.makedirs(output_dir, exist_ok=True)

    # Load summary
    summary_file = os.path.join(results_dir, "simulation_summary.csv")
    if os.path.exists(summary_file):
        summary_df = load_simulation_summary(summary_file)
        print(f"Loaded summary: {len(summary_df)} configurations")

        # Generate summary plots
        plot_summary_heatmap(summary_df, output=os.path.join(output_dir, "heatmap_return.pdf"))
        plot_summary_heatmap(summary_df, metric='Hit rate (% positive trades)',
                            output=os.path.join(output_dir, "heatmap_hitrate.pdf"))
        plot_signals_vs_trades(summary_df, output=os.path.join(output_dir, "signals_vs_trades.pdf"))
        plot_parameter_comparison(summary_df, output=os.path.join(output_dir, "parameter_comparison.pdf"))

    # Load monthly summary
    monthly_file = os.path.join(results_dir, "monthly_summary_all.csv")
    if os.path.exists(monthly_file):
        monthly_df = load_monthly_summary(monthly_file)
        print(f"Loaded monthly data: {len(monthly_df)} records")

        # Generate monthly plots
        plot_monthly_apy(monthly_df, output=os.path.join(output_dir, "monthly_apy_all.pdf"))
        plot_monthly_hit_rate(monthly_df, output=os.path.join(output_dir, "monthly_hitrate_all.pdf"))
        plot_trades_per_month(monthly_df, output=os.path.join(output_dir, "monthly_trades_all.pdf"))

        # Generate filtered plots for each horizon
        for horizon in [7, 14, 30]:
            plot_monthly_apy(monthly_df, horizon=horizon,
                           output=os.path.join(output_dir, f"monthly_apy_horizon{horizon}.pdf"))

    print(f"Analysis plots saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot trading data and simulation result visualizations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Plot 7-day ratio line chart
  python plot_analysis.py --input data.csv --type ratio_line --days 7 --output ratio.pdf

  # Plot histogram
  python plot_analysis.py --input data.csv --type histogram --days 30 --output hist.pdf

  # Generate all analysis plots from simulation results
  python plot_analysis.py --results_dir ./simulation_results --type all_analysis

  # Plot summary heatmap
  python plot_analysis.py --summary ./simulation_results/simulation_summary.csv --type heatmap

  # Plot monthly APY for specific horizon
  python plot_analysis.py --monthly ./simulation_results/monthly_summary_all.csv --type monthly_apy --horizon 7
        """
    )

    # Input sources
    parser.add_argument("--input", type=str, help="Input CSV file (for raw data plots)")
    parser.add_argument("--summary", type=str, help="Simulation summary CSV file")
    parser.add_argument("--monthly", type=str, help="Monthly summary CSV file")
    parser.add_argument("--results_dir", type=str, help="Directory containing simulation results")

    # Plot type
    parser.add_argument("--type", type=str, required=True,
                        choices=["ratio_line", "histogram", "comparison", "annualized",
                                "heatmap", "signals_vs_trades", "monthly_apy", "monthly_hitrate",
                                "monthly_trades", "param_comparison", "all_analysis"],
                        help="Type of plot")

    # Common options
    parser.add_argument("--days", type=int, default=7, help="Number of days to plot")
    parser.add_argument("--offset", type=int, default=0, help="Days before latest to end plot")
    parser.add_argument("--bins", type=int, default=100, help="Number of histogram bins")
    parser.add_argument("--output", type=str, help="Output PDF file")
    parser.add_argument("--output_dir", type=str, help="Output directory for multiple plots")
    parser.add_argument("--show", action="store_true", help="Display plot interactively")

    # Filter options for monthly plots
    parser.add_argument("--horizon", type=int, help="Filter by horizon days")
    parser.add_argument("--upper_pct", type=int, help="Filter by upper percentile")
    parser.add_argument("--lower_pct", type=int, help="Filter by lower percentile")
    parser.add_argument("--floor_bps", type=int, help="Filter by floor bps")

    # Heatmap options
    parser.add_argument("--metric", type=str, default="Annualized return (%)",
                        help="Metric for heatmap visualization")

    args = parser.parse_args()

    # Raw data plots
    if args.type in ["ratio_line", "histogram", "comparison", "annualized"]:
        if not args.input:
            parser.error("--input required for this plot type")
        df = load_data(args.input)

        if args.type == "ratio_line":
            plot_ratio_line(df, args.days, args.offset, args.output, args.show)
        elif args.type == "histogram":
            plot_ratio_histogram(df, args.days, args.offset, args.bins, args.output, args.show)
        elif args.type == "comparison":
            plot_price_comparison(df, args.days, args.offset, args.output, args.show)
        elif args.type == "annualized":
            plot_annualized_return(df, args.days, args.offset, args.output, args.show)

    # Summary plots
    elif args.type in ["heatmap", "signals_vs_trades", "param_comparison"]:
        if not args.summary:
            parser.error("--summary required for this plot type")
        summary_df = load_simulation_summary(args.summary)

        if args.type == "heatmap":
            plot_summary_heatmap(summary_df, args.metric, args.output, args.show)
        elif args.type == "signals_vs_trades":
            plot_signals_vs_trades(summary_df, args.output, args.show)
        elif args.type == "param_comparison":
            plot_parameter_comparison(summary_df, args.output, args.show)

    # Monthly plots
    elif args.type in ["monthly_apy", "monthly_hitrate", "monthly_trades"]:
        if not args.monthly:
            parser.error("--monthly required for this plot type")
        monthly_df = load_monthly_summary(args.monthly)

        if args.type == "monthly_apy":
            plot_monthly_apy(monthly_df, args.horizon, args.upper_pct, args.lower_pct,
                           args.floor_bps, args.output, args.show)
        elif args.type == "monthly_hitrate":
            plot_monthly_hit_rate(monthly_df, args.horizon, args.upper_pct, args.lower_pct,
                                 args.floor_bps, args.output, args.show)
        elif args.type == "monthly_trades":
            plot_trades_per_month(monthly_df, args.horizon, args.upper_pct, args.lower_pct,
                                 args.floor_bps, args.output, args.show)

    # All analysis plots
    elif args.type == "all_analysis":
        if not args.results_dir:
            parser.error("--results_dir required for all_analysis")
        generate_all_analysis_plots(args.results_dir, args.output_dir)
