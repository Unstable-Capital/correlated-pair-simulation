# Lido Price Analysis

Analysis of Lido stETH price change frequency, magnitude, and predictability.

## Output Files

| File | Description |
|------|-------------|
| `oracle_rebalance_daily.csv` | Daily oracle rebalance bps changes |
| `oracle_rebalance_monthly.csv` | Monthly statistics with annualized APY |
| `prediction_model_sweep.csv` | Full comparison of 43 prediction models |
| `interpolation_model_comparison.csv` | Subset of model comparison |
| `lido_price_changes.csv` | Raw price change events |
| `lido_price_changes_annual.csv` | Annual breakdown of price changes |
| `lido_price_change_percentiles.csv` | Percentile statistics |

## Usage

```bash
python 2_exploratory/lido_price_analysis/analyze_lido_price_changes.py
```

