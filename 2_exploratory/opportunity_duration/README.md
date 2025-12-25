# Trade Opportunity Duration Analysis

Analysis of how long trade opportunities (price ratio deviations from mean) persist at different BPS thresholds.

## Methodology

1. **Data Source**:
   - Raw Uniswap V3 wstETH/ETH swaps (318,407 swaps with exact timestamps)
   - Raw Lido transfer data (3.98M price points)
2. **Lido Price**: For each swap, use the last available Lido price before the swap timestamp (no interpolation)
3. **Ratio Calculation**: `ratio = uniswap_mid_price / lido_price` (should hover around 1.0)
4. **Rolling Mean**: Calculated over 7, 14, and 30 day windows with 1st/99th percentile outlier removal
5. **Opportunity Tracking**: Record entry/exit times when ratio exceeds/drops below each BPS threshold from mean
6. **Duration**: Time from entry to exit for each threshold crossing

**Why ratio instead of raw price?**
- wstETH/ETH has a consistent ~3.3%/year uptrend (staking yield)
- Raw price will always be above its rolling mean due to this trend
- Ratio (uniswap/lido) removes this trend, showing true arbitrage opportunities

## Output Format

Each cell shows: `avg_duration (count)` with additional details:
- `d=[...]`: Array of durations in seconds (when count ≤ 20)
- `s=[...]`: Array of swap counts between entry/exit (when all durations are 0)

## Files

| File | Description |
|------|-------------|
| `opportunity_duration_7d.csv` | Monthly breakdown for 7-day rolling mean |
| `opportunity_duration_14d.csv` | Monthly breakdown for 14-day rolling mean |
| `opportunity_duration_30d.csv` | Monthly breakdown for 30-day rolling mean |
| `raw_opportunities_*.csv` | Raw opportunity data with entry/exit timestamps |
| `analyze_opportunity_duration.py` | Analysis script |

## Usage

```bash
python 2_exploratory/opportunity_duration/analyze_opportunity_duration.py \
    --swaps data/mainnet/wsteth_eth_swaps_sorted.csv \
    --lido data/lido/lido_transfers_sorted.csv \
    --output-dir 2_exploratory/opportunity_duration
```
