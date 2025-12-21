# Pool Discovery & Cross-DEX Liquidity Analysis

Tools for discovering liquidity pools across multiple DEXes and chains.

## Tools

| Tool | Source | Purpose |
|------|--------|---------|
| `dexscreener_pools.py` | DexScreener API | Find pools across ALL DEXes (real-time) |
| `uniswap_pools.py` | The Graph | Query Uniswap V3/V4 pools (subgraphs) |
| `multiprotocol_liquidity.py` | The Graph | Multi-protocol comparison (Uniswap/Curve/Balancer) on mainnet |

## Fetching Historical Swap Data

Use `0_collect_data/fetch_subgraph.py`:

```bash
# Fetch Aerodrome swaps for Base (RECOMMENDED - highest liquidity)
python 0_collect_data/fetch_subgraph.py --protocol aerodrome --chain base --pair wsteth/weth --output data/aerodrome_base_swaps.csv

# Fetch Uniswap swaps for Arbitrum
python 0_collect_data/fetch_subgraph.py --protocol uniswap --chain arbitrum --pair wsteth/weth --output data/uniswap_arb_swaps.csv

# Fetch Uniswap swaps for Mainnet
python 0_collect_data/fetch_subgraph.py --protocol uniswap --chain mainnet --pair wsteth/weth --output data/uniswap_mainnet_swaps.csv

# List all available protocols
python 0_collect_data/fetch_subgraph.py --list
```

