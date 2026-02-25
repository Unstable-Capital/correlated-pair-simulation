# wstETH/ETH Trading Simulation

Mean-reversion trading analysis for wstETH/ETH across Mainnet, Base, and Arbitrum.

See [ANALYSIS_STANDARD.md](ANALYSIS_STANDARD.md) for methodology conventions.
See [ANALYSIS_INDEX.md](ANALYSIS_INDEX.md) for full index of all analyses.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Data Refresh

Fetch commands are incremental — they append new records since last run, then sort and deduplicate.
Use `--fresh` to start from scratch.

```bash
# Uniswap swaps
python 0_collect_data/fetch_subgraph.py --protocol uniswap --chain mainnet \
  --pair wsteth/weth --output data/mainnet/wsteth_eth_swaps.csv

# Lido oracle transfers
python 0_collect_data/fetch_subgraph.py --protocol lido --chain mainnet \
  --output data/lido/lido_transfers.csv
```

Output: `data/mainnet/wsteth_eth_swaps_sorted.csv`, `data/lido/lido_transfers_sorted.csv`

For L2 chains, replace `--chain` and `--output` accordingly (see `data/base/`, `data/arbitrum/`).

## Aggregation (optional)

Only needed for `3_trade_strategy/` and `4_simulate/`. The `2_exploratory/` scripts read raw swap data directly.

```bash
python 1_clean_data/aggregate_to_minute.py \
  --uniswap data/mainnet/wsteth_eth_swaps_sorted.csv \
  --lido data/lido/lido_transfers_sorted.csv \
  --output data/mainnet/minute_data.csv
```

## Running Analyses

Exploratory (read raw swaps + lido directly):
```bash
python 2_exploratory/opportunity_duration/analyze_opportunity_duration.py
python 2_exploratory/execution_price_analysis/analyze_execution_price.py
python 2_exploratory/execution_price_analysis/analyze_signal_reversion.py
python 2_exploratory/execution_price_analysis/analyze_capture_missed_block_last.py
python 2_exploratory/twap_mean_reversion/ratio_twap_trading_analysis.py
```

Strategy simulation (requires minute-level aggregated data):
```bash
python 4_simulate/run_batch.py --input data/mainnet/minute_data.csv --output_dir output/mainnet_midprice
```
