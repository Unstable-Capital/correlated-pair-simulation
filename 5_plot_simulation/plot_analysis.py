#!/usr/bin/env python3
"""
Data visualization utilities for trading analysis.
Supports line charts, histograms, and ratio analysis.
"""
import argparse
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot trading data visualizations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Plot 7-day ratio line chart
  python plot_data.py --input data.csv --type ratio_line --days 7 --output ratio.pdf

  # Plot histogram
  python plot_data.py --input data.csv --type histogram --days 30 --output hist.pdf

  # Compare prices
  python plot_data.py --input data.csv --type comparison --days 14 --output compare.pdf
        """
    )
    parser.add_argument("--input", type=str, required=True, help="Input CSV file")
    parser.add_argument("--type", type=str, required=True,
                        choices=["ratio_line", "histogram", "comparison", "annualized"],
                        help="Type of plot")
    parser.add_argument("--days", type=int, default=7, help="Number of days to plot")
    parser.add_argument("--offset", type=int, default=0, help="Days before latest to end plot")
    parser.add_argument("--bins", type=int, default=100, help="Number of histogram bins")
    parser.add_argument("--output", type=str, help="Output PDF file")
    parser.add_argument("--show", action="store_true", help="Display plot interactively")
    args = parser.parse_args()

    df = load_data(args.input)

    if args.type == "ratio_line":
        plot_ratio_line(df, args.days, args.offset, args.output, args.show)
    elif args.type == "histogram":
        plot_ratio_histogram(df, args.days, args.offset, args.bins, args.output, args.show)
    elif args.type == "comparison":
        plot_price_comparison(df, args.days, args.offset, args.output, args.show)
    elif args.type == "annualized":
        plot_annualized_return(df, args.days, args.offset, args.output, args.show)
