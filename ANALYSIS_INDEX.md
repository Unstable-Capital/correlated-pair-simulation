# Analysis Index

Complete index of all analyses in this repository for wstETH/ETH mean-reversion trading.

See [ANALYSIS_STANDARD.md](ANALYSIS_STANDARD.md) for methodology conventions (TWAP calculation, signal levels, execution pricing).

---

## Pipeline Overview

```
0_collect_data/          Raw blockchain data (Uniswap swaps, Lido transfers)
       |
1_clean_data/            Minute-level aggregation with mid-price calculation
       |
2_exploratory/           Signal discovery, parameter tuning, market structure
       |
3_trade_strategy/        Strategy definition (percentile-based mean reversion)
       |
4_simulate/              Batch simulation across parameter grid
       |
5_plot_simulation/       Visualization utilities
```

---

## 0 - Data Collection

### fetch_subgraph.py
Multi-threaded GraphQL subgraph fetcher for Uniswap, Aerodrome, Camelot, Balancer V3, and Lido across Base, Arbitrum, and Mainnet.

| | |
|---|---|
| **Script** | `0_collect_data/fetch_subgraph.py` |
| **Usage** | `python fetch_subgraph.py --protocol uniswap --chain mainnet --pair wsteth/weth --output swaps.csv` |
| **Key args** | `--protocol`, `--chain`, `--pair`, `--pool`, `--threads`, `--fresh` |
| **Output** | CSV with raw swap/transfer records (timestamp, amounts, sqrtPriceX96, gasPrice, etc.) |

---

## 1 - Data Cleaning

### aggregate_to_minute.py
Aggregates raw swap data to interval-level. Converts sqrtPriceX96 to mid-price, merges Uniswap + Lido data, forward-fills gaps.

| | |
|---|---|
| **Script** | `1_clean_data/aggregate_to_minute.py` |
| **Usage** | `python aggregate_to_minute.py --uniswap swaps.csv --lido lido.csv --output minute_data.csv` |
| **Key args** | `--interval` (minutes), `--price_method` (midprice/vwap), `--no-invert` |
| **Output** | CSV: timestamp, uniswap_price, amount0, amount1, amountUSD, gasprice, lido_price |

---

## 2 - Exploratory Analysis

### 2.1 Interval Analysis
Determines minimum aggregation interval for target fill rate per chain.

| | |
|---|---|
| **Script** | `2_exploratory/interval_analysis/analyze_intervals.py` |
| **Output** | Console: fill rates at 1min-24hr intervals |
| **Key finding** | Base 1min (34.8%), Arbitrum 2-3min (35-45%), Mainnet 5-10min (41-57%) |
| **README** | `2_exploratory/interval_analysis/README.md` |

### 2.2 Pool Discovery
Discovers wstETH/WETH liquidity across DEXes and chains.

| | |
|---|---|
| **Scripts** | `2_exploratory/pool_discovery/uniswap_pools.py` - Uniswap V3/V4 via The Graph |
| | `2_exploratory/pool_discovery/dexscreener_pools.py` - Multi-DEX via DexScreener API |
| | `2_exploratory/pool_discovery/multiprotocol_liquidity.py` - Cross-protocol (Uniswap, Curve, Balancer, Maverick) |
| **Output** | Console (JSON/markdown): pool addresses, TVL, volume, fee tiers |
| **Key finding** | Base: Aerodrome $5.2M, Arbitrum: Uniswap V3 $1.4M, Mainnet: Uniswap V3 $14.5M |
| **README** | `2_exploratory/pool_discovery/README.md` |

### 2.3 Price Impact Analysis
Estimates execution cost (slippage) for different trade sizes.

| | |
|---|---|
| **Scripts** | `2_exploratory/aggregator_price_impact/empirical_price_impact.py` - Real quotes from KyberSwap, Odos, ParaSwap |
| | `2_exploratory/aggregator_price_impact/theoretical_price_impact.py` - TVL-based formula |
| **Key args** | `--amounts`, `--chains`, `--slippage` |
| **Output** | JSON/console: price impact by trade size |
| **Key finding** | <0.03% impact for 100 WETH trades across all chains |
| **README** | `2_exploratory/aggregator_price_impact/README.md` |

### 2.4 Lido Price Analysis
Analyzes Lido oracle update frequency, magnitude, and predictability.

| | |
|---|---|
| **Script** | `2_exploratory/lido_price_analysis/analyze_lido_price_changes.py` |
| **Output** | `output/lido_price_changes.csv` - raw change events |
| | `output/lido_price_change_percentiles.csv` - statistical summary |
| | `output/lido_price_changes_annual.csv` - annual breakdown |
| **Key finding** | Daily rebalance ~12:00 UTC, mean 0.75-1.0 bps/day, 99.6% positive. Best prediction: 5-day rolling median (MAE 0.085 bps) |
| **README** | `2_exploratory/lido_price_analysis/README.md` |

### 2.5 Parameter Exploration
Discovers reasonable signal thresholds per chain using percentile and volatility analysis.

| | |
|---|---|
| **Script** | `2_exploratory/parameter_exploration.py` |
| **Usage** | `python parameter_exploration.py --mode ratio --input data.csv --lookback 14` |
| **Key args** | `--mode` (ratio/price), `--lookback` (days) |
| **Output** | PDF with parameter exploration charts |

### 2.6 Monthly Ratio Percentiles
Compares each month's ratio distribution against 2-year baseline.

| | |
|---|---|
| **Script** | `2_exploratory/monthly_ratio_percentiles/analyze_monthly_ratio_percentiles.py` |
| **Output** | `monthly_ratio_percentiles.csv` - full percentile data |
| | `monthly_ratio_percentiles_summary.csv` - 2-year percentile mapping |
| | `ratio_timeseries_with_percentiles.png` - time series with monthly + 2-year percentile bands |

### 2.7 Opportunity Duration Analysis
Measures how long ratio stays outside BPS thresholds (signal persistence).

| | |
|---|---|
| **Script** | `2_exploratory/opportunity_duration/analyze_opportunity_duration.py` |
| **Usage** | `python analyze_opportunity_duration.py --swaps data.csv --lido lido.csv` |
| **Output** | `opportunity_duration_{7,14,30}d.csv` - monthly aggregated duration stats |
| | `raw_opportunities_{7,14,30}d.csv` - raw entry/exit records |
| **Measures** | Duration in blocks from when ratio crosses INTO a BPS threshold to when it crosses OUT |
| **Thresholds** | 5, 10, 15, ... 100 bps (20 levels) |
| **Key finding** | 2024-2025: most opportunities last seconds to minutes; many 0-duration (same-block reversion) |
| **README** | `2_exploratory/opportunity_duration/README.md` |

### 2.8 Execution Price Analysis
Analyzes what execution price is available in block N+1 after detecting a signal in block N.

| | |
|---|---|
| **Script** | `2_exploratory/execution_price_analysis/analyze_execution_price.py` |
| **Output** | `execution_price_block_last_{7,14,30}d.csv` - monthly aggregation by BPS range |
| | `raw_executions_block_last_{7,14,30}d.csv` - raw execution records |
| **Measures** | Profit-relative deviation: `signal_sign * (exec_bps - signal_bps)`. Positive = signal improved by execution time |
| **Modes** | Block-last (default, filters MEV) and all-swaps |
| **Key metric** | `profit_diff` per BPS range (5-10, 10-15, ... 50-55 bps) |
| **Note** | Uses ratio (not raw Uniswap price) for both signal and execution BPS. Over a 1-block delay the Lido price is unchanged, so ratio diff ≈ price diff. |

### 2.9 Signal Reversion Analysis
Measures blocks from signal entry until ratio crosses back through TWAP (zero crossing), with return calculation.

| | |
|---|---|
| **Script** | `2_exploratory/execution_price_analysis/analyze_signal_reversion.py` |
| **Output** | `signal_reversion_{7,14,30}d_{bps_range}.csv` - monthly stats per BPS range |
| | `raw_signals_{7,14,30}d_{bps_range}.csv` - raw signal records |
| **Measures** | blocks_to_revert, return_bps (using actual Uniswap price), net return after borrowing cost |
| **BPS ranges** | (5-10), (10-15), (15-20), ... (50-55) bps |
| **Borrowing cost** | 2% APY, 10x leverage, prorated by blocks held |

### 2.10 Capture & Missed Opportunity Analysis
Analyzes capture efficiency (how much of peak deviation is captured at entry) and missed opportunities (deviations during inactive periods).

| | |
|---|---|
| **Script** | `2_exploratory/execution_price_analysis/analyze_capture_missed_block_last.py` |
| **Output** | `capture_missed_block_last_{7,14,30}d_p{95,98}.csv` - monthly aggregation |
| **Inside periods** | entry_exec_bps, max_exec_bps, capture_rate = entry/max |
| **Outside periods** | max_signal_bps, max_exec_bps (missed opportunity size) |
| **Key finding** | Median capture efficiency 100%; 96.6% of outside periods have insufficient BPS to trade |

### 2.11 Volatility Threshold Analysis
Determines relationship between historical volatility and optimal signal thresholds.

| | |
|---|---|
| **Script** | `2_exploratory/execution_price_analysis/analyze_volatility_threshold.py` |
| **Usage** | `python analyze_volatility_threshold.py --twap-window 14` |
| **Output** | `daily_volatility_stats.csv`, `strategy_comparison.csv`, `monthly_analysis.csv` |
| **Strategies tested** | Fixed threshold, volatility-adjusted, percentile-based |

### 2.12 TWAP Mean-Reversion Trading Simulation
Simulates mean-reversion trades using rolling TWAP with entry/exit visualization.

| | |
|---|---|
| **Scripts** | `2_exploratory/twap_mean_reversion/twap_core.py` - core library + single-config runner |
| | `2_exploratory/twap_mean_reversion/twap_batch.py` - multi-config batch runner (Rust-accelerated) |
| | `2_exploratory/twap_mean_reversion/run_all.sh` - full regeneration orchestrator (all chains + summaries) |
| **Rust extension** | `2_exploratory/twap_mean_reversion/rust_ext/` - PyO3 module: Fenwick-tree TWAP, multi-config signal/trade loop |
| **Batch usage** | `python twap_batch.py --twap-days 7 14 30 --threshold-bps 5 10 --exec-delay 0 1 [--no-plots]` |
| **Key args** | `--twap-days` or `--window-blocks`, `--threshold-bps`, `--exec-delay`, `--interpolate-lido`, `--chain`, `--plot-delays`, `--dpi` |
| **Output** | `ratio_twap_{window}_{bps}bps_d{delay}_trading.png` - chart with ratio, TWAP, bands, entry/exit markers |
| | `twap_{window}_{bps}bps_d{delay}_trades.csv` - trade records with bps_return |
| | `twap_{window}_{bps}bps_d{delay}_entry_signals.csv` - signal records |
| **Output dirs** | `output_price/` (mainnet), `output_price_interpolate_lido/` (mainnet+lido interp), `output_price_base/` (base) |
| **Caching** | Pickle cache in `.cache/` dir, invalidated when source CSVs change |
| **Performance** | Full regen ~23 min (mainnet+base, 6 batches + summaries). Rust TWAP+signals ~10s per batch. |
| **Build** | `cd rust_ext && maturin develop --release` (requires Rust toolchain) |

### 2.13 Strategy Summary & Quarterly Breakdown
Compares all TWAP strategy configurations side by side, with quarterly drill-down.

| | |
|---|---|
| **Scripts** | `2_exploratory/twap_mean_reversion/twap_summarize.py` - all-time strategy comparison |
| | `2_exploratory/twap_mean_reversion/twap_quarterly.py` - quarterly breakdown per config |
| **Usage** | `python twap_summarize.py [--data-dir ...] [--output-dir ...]` |
| **Output** | `strategy_summary_all.csv`, `quarterly_summary.csv`, `quarterly_summary.md` |

### 2.14 Data Collection Block Planning
Computes deduplicated block sets across all TWAP profiles for aggregator data collection, with delay expansion.

| | |
|---|---|
| **Script** | `2_exploratory/twap_mean_reversion/twap_collection_blocks.py` |
| **Usage** | `python twap_collection_blocks.py --max-delay 3 [--windows 7d 14d] [--thresholds 5 10]` |
| **Input** | d0 trade/signal CSVs from `twap_batch.py` |
| **Output** | `collection_blocks_d{n}.csv` - merged intervals (type, start_block, end_block) |
| | `collection_summary_d{n}.csv` - per-quarter block counts by type |
| **Block types** | trade (entry+exit), signal (entry), threshold (full range, lowest threshold per window) |
| **Delay expansion** | d_n extends each interval end by +n blocks, then re-merges |
| **Key finding** | Mainnet: ~3.27M combined blocks at d0, threshold ranges dominate (~99.9%) |

### 2.15 Regime Analysis
Classifies market regimes based on mean-reversion speed.

| | |
|---|---|
| **Script** | `2_exploratory/regime_analysis/analyze_regimes.py` |
| **Output** | `regime_summary_by_month.csv` - monthly regime classification |
| | `regime_transitions.csv` - regime change events |
| | `window_performance_by_regime.csv` - TWAP window effectiveness per regime |
| | `rolling_regime_indicators.csv` - block-level indicators for live use |
| | `regime_recommendations.csv` - regime-based trading recommendations |
| **Regimes** | Fast (<500 blocks), Normal (500-1500), Slow (>1500) |

### 2.16 Address Activity Analysis
Scans specific addresses for wstETH/ETH trading patterns and cross-references with ratio percentiles.

| | |
|---|---|
| **Scripts** | `2_exploratory/address_activity_analysis/scan_base_address.py` - scans Base address for swaps/lending |
| | `2_exploratory/address_activity_analysis/cross_reference_percentiles.py` - maps transactions to ratio percentiles |
| **Output** | `address_activity.csv`, `tx_percentiles_*.csv` |

---

## 3 - Trade Strategy

### mean_reversion.py
Percentile-based mean reversion strategy. Uses ratio (lido_price/uniswap_price) for signal, actual uniswap_price for P&L.

| | |
|---|---|
| **Script** | `3_trade_strategy/mean_reversion.py` |
| **Usage** | `python mean_reversion.py --input minute_data.csv --horizon 7 --upper_pct 95 --lower_pct 5 --floor_bps 10` |
| **Key args** | `--horizon` (days), `--upper_pct`/`--lower_pct` (percentile thresholds), `--floor_bps`, `--run_all` |
| **Output** | `*_trades.csv` - executed trades with entry/exit, duration, return |
| | `*_signals.csv` - all detected signals |
| | `*_monthly.csv` - monthly APY breakdown |
| | `*_inside_signal_periods.csv` - capture efficiency during active signals |
| | `*_outside_signal_periods.csv` - missed opportunities during inactive periods |

**Strategy logic:**
- Long when ratio > upper percentile (wstETH cheap on Uniswap relative to Lido)
- Short when ratio < lower percentile (wstETH expensive)
- Exit on mean reversion (ratio crosses TWAP)
- Floor filter: only trade when |bps_diff| >= floor_bps

---

## 4 - Simulation

### run_batch.py
Parallel batch execution across parameter grid.

| | |
|---|---|
| **Script** | `4_simulate/run_batch.py` |
| **Usage** | `python run_batch.py --input minute_data.csv --output_dir results/` |
| **Key args** | `--percentiles` (default: 90/10, 95/5, 98/2), `--horizons` (default: 7, 14, 30d), `--floor_bps` (default: 10, 15, 20) |
| **Output** | `simulation_summary.csv` - all 27 scenarios compared |
| | `signal_analysis_summary.md` - markdown report of signal effectiveness |
| | Per-scenario directories with full trade/signal/monthly CSVs |
| **Best result** | 7d/90-10/15bps: 71.4% annualized return, 128 trades |
| **Analysis** | `output/mainnet_midprice/signal_analysis_summary.md`, `4_simulate/signal_period_analysis.md` |

---

## 5 - Visualization

### plot_analysis.py
Plotting utilities for ratio time series, histograms, and simulation results.

| | |
|---|---|
| **Script** | `5_plot_simulation/plot_analysis.py` |
| **Usage** | `python plot_analysis.py --input data.csv --type ratio_line --days 7 --output chart.pdf` |
| **Plot types** | ratio_line, ratio_histogram, price_line, price_histogram, simulation_trades |
| **Key args** | `--type`, `--days`, `--offset`, `--bins`, `--horizon`, `--metric` |
| **Output** | PDF plots |

---

## Similarity Note: Analyses 2.7, 2.8, 2.9

These three analyses in `2_exploratory/execution_price_analysis/` measure different aspects of the same signal lifecycle:

| Analysis | Question answered | Metric | Duration definition |
|----------|-------------------|--------|---------------------|
| **2.7 Opportunity Duration** | How long does the opportunity window stay open? | Blocks from crossing INTO threshold to crossing OUT | Threshold-relative (e.g., ratio stays >5bps from TWAP) |
| **2.8 Execution Price** | What price can I actually get when I act on a signal? | profit_diff = exec_bps - signal_bps | N/A (single-block comparison: block N vs N+1) |
| **2.9 Signal Reversion** | How long until full mean reversion completes, and what's the P&L? | Blocks until ratio crosses back through TWAP + return_bps | Zero-crossing (ratio-TWAP changes sign) |

In short: **2.7** = window size, **2.8** = execution quality, **2.9** = round-trip duration + return.

---

## Archive

Legacy scripts in `archive/` for historical reference:
- `get_factory_events.py` - Uniswap factory event collection
- `add_symbols.py` - Token symbol enrichment
- `get_specific_pool_info.py` - Historical pool balance fetching
- `search_pools.py` - Pool search utilities
- `calculate_rsi.py`, `calculate_swap_interval.py`, `calculate_price_normal_distribution.py` - Early analysis scripts
