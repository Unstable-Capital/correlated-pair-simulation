# Interval Fill Rate Analysis

Analysis of how frequently trades occur in wstETH/ETH pools across different chains, and what interval length is needed to achieve meaningful data coverage.

## Usage

```bash
# Analyze all chains
./analyze_intervals.py --all

# Analyze single chain
./analyze_intervals.py --csv data/base/wsteth_eth_swaps_sorted.csv --name Base

# Use different target fill rate
./analyze_intervals.py --all --target 50
```
