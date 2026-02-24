# Analysis Standards

## TWAP Calculation

**Price Level**: Use last price of each block (highest `logIndex`) to filter MEV sandwich attacks. Mid-block prices are manipulable; end-of-block prices reflect post-arbitrage equilibrium.

**Empty Blocks**: Two equivalent approaches:
1. Forward-fill: assign prior block's price to blocks without transactions
2. Duration-weighted: weight each price by duration until next transaction (empty blocks extend the duration)

**Outlier Removal**: Apply 1/99th percentile filtering within each rolling window. Ratios outside this range are excluded from TWAP calculation. Requires minimum 10 data points in window.

**Window Sizes**: Standard windows are 7, 14, and 30 days.

## wstETH/Lido Price Drift Analysis

**Signal Detection**: Use `ratio = uniswap_mid_price / lido_price`. The ratio captures deviation from fair value (Lido staking rate). Signal triggers when `|ratio - TWAP| >= threshold_bps`.

**Return Calculation**: Use raw Uniswap price, not ratio. Returns are realized in ETH terms from actual pool execution, independent of Lido rate changes during the position.

## Signal and Trading Opportunity Levels

Three distinct levels of analysis:

| Level | Definition | Use Case |
|-------|------------|----------|
| **Block Signal** | All blocks where `\|bps_diff\| >= threshold` | Potential triggers from signal monitor; requires position check before acting |
| **Entry Signal** | First signal block after exiting signal region | Count of region entries; represents flip from outside to inside threshold |
| **Trade** | Entry signal that closes via mean reversion | Completed round-trips; entry signals without reversion before next entry are excluded |

**Entry Signal Logic**: A new entry occurs only when price crosses INTO the threshold region from outside. Consecutive blocks above threshold are one entry, not multiple.

**Trade Logic**: Trade = entry + exit via mean reversion (ratio crosses back through TWAP). If a new entry signal appears before mean reversion, only the first entry counts as a trade. Unclosed positions at data end are excluded or marked separately.

## Execution Price Analysis

**Signal Block**: Block N where signal is detected (end-of-block price)

**Execution Block**: Block N+1; earliest realistic execution after observing signal

**Execution Price**: Last swap price of block N+1 (not signal block price)
