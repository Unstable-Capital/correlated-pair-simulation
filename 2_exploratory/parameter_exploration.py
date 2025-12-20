#!/usr/bin/env python3
"""
Exploratory analysis to discover reasonable parameter values for adaptive trading strategy.

This script analyzes your historical data to determine:
1. What BPS deviations correspond to each percentile
2. Volatility distribution and regime boundaries
3. Reasonable floor BPS values
4. How these metrics vary across different time periods

Run this BEFORE setting adaptive strategy parameters.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def load_data(file_path, mode="price"):
    """
    Load minute-level CSV and prepare for analysis.
    """
    df = pd.read_csv(file_path)
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    df.sort_values('datetime', inplace=True)
    df.set_index('datetime', inplace=True)

    if mode == "ratio":
        df['signal'] = df['lido_price'] / df['uniswap_price']
    else:  # price mode
        df['signal'] = df['uniswap_price']

    return df


def compute_rolling_metrics(df, lookback_days):
    """Compute rolling statistics for analysis."""
    signal = df['signal']

    df = df.copy()
    df['mu'] = signal.rolling(f"{lookback_days}D").mean()
    df['sigma'] = signal.rolling(f"{lookback_days}D").std()

    # Compute percentiles
    for pct in [99, 97, 95, 93, 90, 85, 80]:
        df[f'pct_{pct}'] = signal.rolling(f"{lookback_days}D").quantile(pct / 100.0)
        df[f'pct_{100-pct}'] = signal.rolling(f"{lookback_days}D").quantile((100 - pct) / 100.0)

    # Convert percentile thresholds to BPS deviation from mean
    for pct in [99, 97, 95, 93, 90, 85, 80]:
        df[f'bps_at_pct_{pct}'] = (df[f'pct_{pct}'] - df['mu']) / df['mu'] * 10000
        df[f'bps_at_pct_{100-pct}'] = (df['mu'] - df[f'pct_{100-pct}']) / df['mu'] * 10000

    # Volatility metrics
    df['vol_7d'] = signal.rolling("7D").std()
    df['vol_14d'] = signal.rolling("14D").std()
    df['vol_30d'] = signal.rolling("30D").std()
    df['vol_90d'] = signal.rolling("90D").std()

    # Relative volatility (current vs long-term)
    df['vol_ratio_7d_90d'] = df['vol_7d'] / df['vol_90d']
    df['vol_percentile'] = df['vol_7d'].rolling("90D").rank(pct=True)

    return df.dropna()


def analyze_bps_at_percentiles(df, lookback_days):
    """Analyze what BPS deviation corresponds to each percentile."""
    print(f"\n{'='*60}")
    print(f"BPS DEVIATION AT EACH PERCENTILE (lookback={lookback_days}D)")
    print(f"{'='*60}")

    results = {}
    for pct in [99, 97, 95, 93, 90, 85, 80]:
        col = f'bps_at_pct_{pct}'
        if col in df.columns:
            stats = df[col].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
            results[pct] = {
                'mean': stats['mean'],
                'median': stats['50%'],
                'p10': stats['10%'],
                'p25': stats['25%'],
                'p75': stats['75%'],
                'p90': stats['90%'],
            }
            print(f"\n{pct}th percentile → BPS deviation:")
            print(f"  Mean:   {stats['mean']:.1f} bps")
            print(f"  Median: {stats['50%']:.1f} bps")
            print(f"  Range:  {stats['10%']:.1f} - {stats['90%']:.1f} bps (10th-90th)")

    return results


def analyze_volatility_distribution(df):
    """Analyze volatility distribution to determine regime boundaries."""
    print(f"\n{'='*60}")
    print("VOLATILITY DISTRIBUTION ANALYSIS")
    print(f"{'='*60}")

    vol_col = 'vol_ratio_7d_90d'
    if vol_col not in df.columns:
        print("Volatility ratio column not found")
        return {}

    stats = df[vol_col].describe(percentiles=[0.1, 0.2, 0.25, 0.33, 0.5, 0.66, 0.75, 0.8, 0.9])

    print(f"\nVolatility Ratio (7d vol / 90d vol):")
    print(f"  Mean:   {stats['mean']:.3f}")
    print(f"  Median: {stats['50%']:.3f}")
    print(f"  Min:    {stats['min']:.3f}")
    print(f"  Max:    {stats['max']:.3f}")

    print(f"\nSuggested Regime Boundaries:")
    print(f"  Low vol:    ratio < {stats['33%']:.3f} (bottom third)")
    print(f"  Medium vol: {stats['33%']:.3f} - {stats['66%']:.3f}")
    print(f"  High vol:   ratio > {stats['66%']:.3f} (top third)")

    return {
        'low_threshold': stats['33%'],
        'high_threshold': stats['66%'],
        'percentiles': stats.to_dict()
    }


def analyze_bps_by_vol_regime(df, lookback_days):
    """Analyze BPS at percentiles segmented by volatility regime."""
    print(f"\n{'='*60}")
    print("BPS AT 95th PERCENTILE BY VOLATILITY REGIME")
    print(f"{'='*60}")

    vol_col = 'vol_ratio_7d_90d'
    bps_col = f'bps_at_pct_95'

    if vol_col not in df.columns or bps_col not in df.columns:
        print("Required columns not found")
        return {}

    # Define regimes using terciles
    low_thresh = df[vol_col].quantile(0.33)
    high_thresh = df[vol_col].quantile(0.66)

    df = df.copy()
    df['vol_regime'] = pd.cut(
        df[vol_col],
        bins=[-np.inf, low_thresh, high_thresh, np.inf],
        labels=['low', 'medium', 'high']
    )

    results = {}
    for regime in ['low', 'medium', 'high']:
        subset = df[df['vol_regime'] == regime][bps_col]
        if len(subset) > 0:
            results[regime] = {
                'count': len(subset),
                'mean': subset.mean(),
                'median': subset.median(),
                'p10': subset.quantile(0.1),
                'p90': subset.quantile(0.9),
            }
            print(f"\n{regime.upper()} volatility regime:")
            print(f"  Sample size: {len(subset)} minutes")
            print(f"  BPS at 95th pct - Mean: {subset.mean():.1f}, Median: {subset.median():.1f}")
            print(f"  BPS range (10th-90th): {subset.quantile(0.1):.1f} - {subset.quantile(0.9):.1f}")

    return results


def suggest_floor_bps(df):
    """Suggest floor BPS based on minimum viable signal strength."""
    print(f"\n{'='*60}")
    print("FLOOR BPS RECOMMENDATIONS")
    print(f"{'='*60}")

    # Look at 95th percentile BPS in low volatility periods
    vol_col = 'vol_ratio_7d_90d'
    bps_col = 'bps_at_pct_95'

    if vol_col not in df.columns or bps_col not in df.columns:
        print("Required columns not found")
        return {}

    # Low vol is bottom 25%
    low_vol_threshold = df[vol_col].quantile(0.25)
    low_vol_data = df[df[vol_col] < low_vol_threshold][bps_col]

    if len(low_vol_data) == 0:
        print("No low volatility data found")
        return {}

    p10 = low_vol_data.quantile(0.10)
    p25 = low_vol_data.quantile(0.25)
    p50 = low_vol_data.quantile(0.50)

    print(f"\nIn LOW volatility periods (bottom 25%), the 95th percentile BPS is:")
    print(f"  10th percentile: {p10:.1f} bps")
    print(f"  25th percentile: {p25:.1f} bps")
    print(f"  50th percentile: {p50:.1f} bps")

    print(f"\nSuggested floor BPS values:")
    print(f"  Conservative: {max(15, int(p50)):.0f} bps (floor triggers ~50% in low vol)")
    print(f"  Moderate:     {max(12, int(p25)):.0f} bps (floor triggers ~25% in low vol)")
    print(f"  Aggressive:   {max(10, int(p10)):.0f} bps (floor triggers ~10% in low vol)")

    return {
        'conservative': max(15, int(p50)),
        'moderate': max(12, int(p25)),
        'aggressive': max(10, int(p10)),
    }


def suggest_adaptive_percentiles(bps_by_regime):
    """Suggest adaptive percentile adjustments based on regime analysis."""
    print(f"\n{'='*60}")
    print("ADAPTIVE PERCENTILE RECOMMENDATIONS")
    print(f"{'='*60}")

    if not bps_by_regime:
        print("No regime data available")
        return {}

    # Target: keep effective BPS roughly consistent across regimes
    # Use medium vol as baseline
    if 'medium' not in bps_by_regime:
        print("Medium volatility regime data not found")
        return {}

    target_bps = bps_by_regime['medium']['median']

    print(f"\nTarget BPS (medium vol median): {target_bps:.1f} bps")
    print(f"\nTo maintain ~{target_bps:.0f} bps across regimes:")

    suggestions = {}
    for regime in ['low', 'medium', 'high']:
        if regime in bps_by_regime:
            regime_bps = bps_by_regime[regime]['median']

            if regime_bps <= 0:
                suggested_pct = 95
            else:
                # Calculate adjustment based on ratio to target
                # ratio < 1: regime gives more BPS than target → use lower percentile
                # ratio > 1: regime gives less BPS than target → use higher percentile
                ratio = target_bps / regime_bps
                adjustment = (ratio - 1) * 10  # positive if need higher pct, negative if need lower

                suggested_pct = int(95 + adjustment)
                suggested_pct = max(80, min(99, suggested_pct))  # Clamp to valid range

            suggestions[regime] = suggested_pct
            print(f"  {regime.upper():8} vol: use {suggested_pct}th percentile (current median: {regime_bps:.1f} bps)")

    return suggestions


def plot_analysis(df, output_pdf, lookback_days):
    """Generate visualization plots."""
    with PdfPages(output_pdf) as pdf:
        # Plot 1: BPS at different percentiles over time
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Parameter Exploration Analysis (lookback={lookback_days}D)', fontsize=14)

        # 1a: BPS at 95th percentile over time
        ax = axes[0, 0]
        if 'bps_at_pct_95' in df.columns:
            df['bps_at_pct_95'].plot(ax=ax, alpha=0.7, linewidth=0.5)
            ax.axhline(df['bps_at_pct_95'].median(), color='red', linestyle='--', label='Median')
            ax.set_title('BPS at 95th Percentile Over Time')
            ax.set_ylabel('BPS')
            ax.legend()

        # 1b: Volatility ratio over time
        ax = axes[0, 1]
        if 'vol_ratio_7d_90d' in df.columns:
            df['vol_ratio_7d_90d'].plot(ax=ax, alpha=0.7, linewidth=0.5)
            ax.axhline(1.0, color='gray', linestyle='-', alpha=0.5)
            ax.axhline(df['vol_ratio_7d_90d'].quantile(0.33), color='green', linestyle='--', label='Low/Med boundary')
            ax.axhline(df['vol_ratio_7d_90d'].quantile(0.66), color='red', linestyle='--', label='Med/High boundary')
            ax.set_title('Volatility Ratio (7d/90d) Over Time')
            ax.set_ylabel('Vol Ratio')
            ax.legend()

        # 1c: Distribution of BPS at 95th percentile
        ax = axes[1, 0]
        if 'bps_at_pct_95' in df.columns:
            df['bps_at_pct_95'].hist(ax=ax, bins=50, alpha=0.7, edgecolor='black')
            ax.axvline(df['bps_at_pct_95'].median(), color='red', linestyle='--', label=f"Median: {df['bps_at_pct_95'].median():.1f}")
            ax.set_title('Distribution of BPS at 95th Percentile')
            ax.set_xlabel('BPS')
            ax.legend()

        # 1d: Distribution of volatility ratio
        ax = axes[1, 1]
        if 'vol_ratio_7d_90d' in df.columns:
            df['vol_ratio_7d_90d'].hist(ax=ax, bins=50, alpha=0.7, edgecolor='black')
            ax.axvline(1.0, color='gray', linestyle='-', alpha=0.5, label='Baseline (1.0)')
            ax.set_title('Distribution of Volatility Ratio')
            ax.set_xlabel('Vol Ratio (7d/90d)')
            ax.legend()

        plt.tight_layout()
        pdf.savefig(fig)
        plt.close()

        # Plot 2: BPS at different percentiles comparison
        fig, ax = plt.subplots(figsize=(12, 6))

        pct_cols = [f'bps_at_pct_{p}' for p in [99, 97, 95, 93, 90, 85, 80] if f'bps_at_pct_{p}' in df.columns]
        if pct_cols:
            medians = [df[col].median() for col in pct_cols]
            p10s = [df[col].quantile(0.1) for col in pct_cols]
            p90s = [df[col].quantile(0.9) for col in pct_cols]

            labels = [col.replace('bps_at_pct_', '') + 'th' for col in pct_cols]
            x = range(len(labels))

            ax.bar(x, medians, alpha=0.7, label='Median')
            ax.errorbar(x, medians, yerr=[np.array(medians)-np.array(p10s), np.array(p90s)-np.array(medians)],
                       fmt='none', color='black', capsize=5, label='10th-90th range')
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_xlabel('Percentile')
            ax.set_ylabel('BPS Deviation from Mean')
            ax.set_title('BPS Deviation at Different Percentiles')
            ax.legend()

        plt.tight_layout()
        pdf.savefig(fig)
        plt.close()

        # Plot 3: BPS by volatility regime
        fig, ax = plt.subplots(figsize=(10, 6))

        vol_col = 'vol_ratio_7d_90d'
        bps_col = 'bps_at_pct_95'

        if vol_col in df.columns and bps_col in df.columns:
            low_thresh = df[vol_col].quantile(0.33)
            high_thresh = df[vol_col].quantile(0.66)

            df_temp = df.copy()
            df_temp['vol_regime'] = pd.cut(
                df_temp[vol_col],
                bins=[-np.inf, low_thresh, high_thresh, np.inf],
                labels=['Low Vol', 'Medium Vol', 'High Vol']
            )

            df_temp.boxplot(column=bps_col, by='vol_regime', ax=ax)
            ax.set_title('BPS at 95th Percentile by Volatility Regime')
            ax.set_xlabel('Volatility Regime')
            ax.set_ylabel('BPS')
            plt.suptitle('')  # Remove automatic title

        plt.tight_layout()
        pdf.savefig(fig)
        plt.close()

    print(f"\nPlots saved to: {output_pdf}")


def run_exploration(input_file, mode, lookback_days, output_dir):
    """Run full exploratory analysis."""
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'#'*60}")
    print(f"PARAMETER EXPLORATION ANALYSIS")
    print(f"{'#'*60}")
    print(f"Input file: {input_file}")
    print(f"Mode: {mode}")
    print(f"Lookback: {lookback_days} days")

    # Load data
    df = load_data(input_file, mode)
    print(f"Loaded {len(df)} records")
    print(f"Date range: {df.index.min()} to {df.index.max()}")

    # Compute metrics
    df = compute_rolling_metrics(df, lookback_days)
    print(f"After computing metrics: {len(df)} records")

    # Run analyses
    bps_results = analyze_bps_at_percentiles(df, lookback_days)
    vol_results = analyze_volatility_distribution(df)
    bps_by_regime = analyze_bps_by_vol_regime(df, lookback_days)
    floor_suggestions = suggest_floor_bps(df)
    adaptive_suggestions = suggest_adaptive_percentiles(bps_by_regime)

    # Generate plots
    output_pdf = os.path.join(output_dir, f"parameter_exploration_A{lookback_days}.pdf")
    plot_analysis(df, output_pdf, lookback_days)

    # Save summary
    summary = {
        'lookback_days': lookback_days,
        'bps_at_percentiles': bps_results,
        'volatility_regimes': vol_results,
        'bps_by_regime': bps_by_regime,
        'floor_suggestions': floor_suggestions,
        'adaptive_percentile_suggestions': adaptive_suggestions,
    }

    summary_file = os.path.join(output_dir, f"parameter_exploration_A{lookback_days}.txt")
    with open(summary_file, 'w') as f:
        f.write("PARAMETER EXPLORATION SUMMARY\n")
        f.write("="*60 + "\n\n")

        f.write("FLOOR BPS SUGGESTIONS:\n")
        for level, value in floor_suggestions.items():
            f.write(f"  {level}: {value} bps\n")

        f.write("\nADAPTIVE PERCENTILE SUGGESTIONS:\n")
        for regime, pct in adaptive_suggestions.items():
            f.write(f"  {regime} vol: use {pct}th percentile\n")

        f.write("\nVOLATILITY REGIME BOUNDARIES:\n")
        if vol_results:
            f.write(f"  Low/Medium: {vol_results.get('low_threshold', 'N/A'):.3f}\n")
            f.write(f"  Medium/High: {vol_results.get('high_threshold', 'N/A'):.3f}\n")

    print(f"\nSummary saved to: {summary_file}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Exploratory analysis for adaptive trading parameters",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python parameter_exploration.py --mode ratio --input data.csv --lookback 14
  python parameter_exploration.py --mode price --input swaps.csv --lookback 7 --output_dir exploration_results
        """
    )
    parser.add_argument("--mode", type=str, choices=["ratio", "price"], required=True,
                        help="Trading mode")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to minute-level CSV file")
    parser.add_argument("--lookback", type=int, default=14,
                        help="Lookback period in days (default: 14)")
    parser.add_argument("--output_dir", type=str, default="exploration_results",
                        help="Output directory for results")

    args = parser.parse_args()

    run_exploration(args.input, args.mode, args.lookback, args.output_dir)
