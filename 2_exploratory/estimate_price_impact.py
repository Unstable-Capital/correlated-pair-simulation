#!/usr/bin/env python3
"""
Estimate price impact based on pool TVL and trade size.
Uses Uniswap V3 subgraph to fetch pool liquidity data.
"""
import os
import argparse
import requests
import json
import math

# Subgraph URLs
SUBGRAPH_URLS = {
    "base": "https://gateway.thegraph.com/api/" + os.environ["THE_GRAPH_API_KEY"] + "/subgraphs/id/HMuAwufqZ1YCRmzL2SfHTVkzZovC9VL2UAKhjvRqKiR1",
    "mainnet": "https://gateway.thegraph.com/api/" + os.environ["THE_GRAPH_API_KEY"] + "/subgraphs/id/5zvR82QoaXYFyDEKLZ9t6v9adgnptxYpKpSbxtgVENFV",
    "arbitrum": "https://gateway.thegraph.com/api/" + os.environ["THE_GRAPH_API_KEY"] + "/subgraphs/id/FbCGRftH4a3yZugY7TnbYgPJVEv2LvMT6oF1fxPe9aJM",
}

POOL_ADDRESSES = {
    "base": "0x20e068d76f9e90b90604500b84c7e19dcb923e7e",
    "mainnet": "0x109830a1aaad605bbf02a9dfa7b0b92ec2fb7daa",
    "arbitrum": "0x35218a1cbac5bbc3e57fd9bd38219d37571b3537",
}


def fetch_pool_data(subgraph_url, pool_address):
    """Fetch pool data from Uniswap V3 subgraph."""
    query = """
    query pool($pool: ID!) {
      pool(id: $pool) {
        id
        token0 {
          id
          symbol
          decimals
        }
        token1 {
          id
          symbol
          decimals
        }
        feeTier
        liquidity
        sqrtPrice
        tick
        totalValueLockedUSD
        totalValueLockedToken0
        totalValueLockedToken1
        volumeUSD
        txCount
      }
    }
    """

    variables = {"pool": pool_address.lower()}
    payload = {"query": query, "variables": variables}

    response = requests.post(subgraph_url, json=payload)
    if response.status_code != 200:
        raise Exception(f"Query failed: {response.text}")

    result = response.json()
    if "errors" in result:
        raise Exception(f"GraphQL errors: {result['errors']}")

    return result["data"]["pool"]


def estimate_price_impact_v3(trade_size_usd, tvl_usd, fee_tier_bps):
    """
    Estimate price impact for Uniswap V3.

    For concentrated liquidity, impact depends on liquidity depth.
    Simplified model: impact ≈ trade_size / (2 * effective_liquidity)

    In practice, V3 liquidity is concentrated, so we use a multiplier.
    """
    # For V3, effective liquidity in range is typically 2-10x more efficient than V2
    # But liquidity outside current range doesn't help
    # Use conservative estimate: effective_liquidity ≈ TVL * 0.5 (assume 50% in active range)

    effective_liquidity = tvl_usd * 0.5

    # Constant product impact formula
    # price_impact = trade_size / (trade_size + liquidity)
    # Simplified for small trades: impact ≈ trade_size / liquidity

    price_impact_pct = (trade_size_usd / effective_liquidity) * 100
    price_impact_bps = price_impact_pct * 100

    return price_impact_bps


def estimate_price_impact_constant_product(trade_size_usd, tvl_usd):
    """
    Classic constant product AMM price impact.

    For x * y = k:
    price_impact = trade_size / (trade_size + reserve)

    For small trades: ≈ trade_size / reserve
    """
    # Assume half of TVL is the relevant reserve
    reserve = tvl_usd / 2

    # Exact formula for price impact
    price_impact_pct = (trade_size_usd / (trade_size_usd + reserve)) * 100
    price_impact_bps = price_impact_pct * 100

    return price_impact_bps


def main():
    parser = argparse.ArgumentParser(description="Estimate price impact from pool TVL")
    parser.add_argument("--chain", type=str, default="base",
                        choices=list(SUBGRAPH_URLS.keys()),
                        help="Chain to analyze: base, mainnet, or arbitrum")
    parser.add_argument("--pool", type=str, default=None,
                        help="Pool address (optional, defaults to wstETH/ETH for the chain)")
    parser.add_argument("--trade_sizes", type=str, default="100,1000,5000,10000,50000,100000",
                        help="Comma-separated trade sizes in USD")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for results")
    args = parser.parse_args()

    # Resolve pool address and subgraph URL
    chain = args.chain
    pool_address = args.pool or POOL_ADDRESSES.get(chain)
    subgraph_url = SUBGRAPH_URLS[chain]

    print(f"Chain: {chain}")
    print(f"Fetching pool data for {pool_address}...")
    pool = fetch_pool_data(subgraph_url, pool_address)

    if not pool:
        print("Pool not found!")
        return

    # Parse pool data
    token0 = pool["token0"]["symbol"]
    token1 = pool["token1"]["symbol"]
    fee_tier_raw = int(pool["feeTier"])
    fee_tier = fee_tier_raw / 100  # feeTier 100 = 0.01% = 1 bps, 500 = 0.05% = 5 bps
    tvl_usd = float(pool["totalValueLockedUSD"])
    tvl_token0 = float(pool["totalValueLockedToken0"])
    tvl_token1 = float(pool["totalValueLockedToken1"])
    volume_usd = float(pool["volumeUSD"])
    tx_count = int(pool["txCount"])

    print(f"\n{'='*60}")
    print(f"POOL INFORMATION: {token0}/{token1}")
    print(f"{'='*60}")
    print(f"Pool Address: {pool_address}")
    print(f"Fee Tier: {fee_tier:.2f} bps ({fee_tier/100:.2f}%)")
    print(f"Total Value Locked: ${tvl_usd:,.2f}")
    print(f"  - {token0}: {tvl_token0:,.4f}")
    print(f"  - {token1}: {tvl_token1:,.4f}")
    print(f"Total Volume: ${volume_usd:,.2f}")
    print(f"Transaction Count: {tx_count:,}")

    # Parse trade sizes
    trade_sizes = [float(x) for x in args.trade_sizes.split(",")]

    print(f"\n{'='*60}")
    print("ESTIMATED PRICE IMPACT BY TRADE SIZE")
    print(f"{'='*60}")
    print(f"\n{'Trade Size':>12} | {'Impact (bps)':>12} | {'+ Fee':>10} | {'Total Cost':>12}")
    print("-" * 55)

    results = []
    for size in trade_sizes:
        impact_bps = estimate_price_impact_v3(size, tvl_usd, fee_tier)
        total_cost = impact_bps + fee_tier

        results.append({
            "trade_size_usd": size,
            "price_impact_bps": impact_bps,
            "fee_bps": fee_tier,
            "total_cost_bps": total_cost,
        })

        print(f"${size:>11,.0f} | {impact_bps:>11.2f} | {fee_tier:>9.1f} | {total_cost:>11.2f}")

    print(f"\n{'='*60}")
    print("COST SUMMARY FOR SIMULATION")
    print(f"{'='*60}")
    print(f"\nPool fee (fixed): {fee_tier:.1f} bps")
    print(f"Gas cost on Base: ~0.5-2 bps (negligible)")
    print(f"\nRecommended cost assumptions:")

    # Find trade size buckets
    for size in [1000, 10000, 50000]:
        impact = estimate_price_impact_v3(size, tvl_usd, fee_tier)
        total = impact + fee_tier + 1  # +1 for gas
        print(f"  ${size:,} trades: ~{total:.1f} bps total cost")

    print(f"\n{'='*60}")
    print("PROFITABILITY THRESHOLDS")
    print(f"{'='*60}")

    # Based on earlier exploration results
    print(f"\nWith 30-day lookback (95th percentile = ~14 bps median):")
    for size in [1000, 10000, 50000]:
        impact = estimate_price_impact_v3(size, tvl_usd, fee_tier)
        total_cost = impact + fee_tier + 1
        profit_margin = 14 - total_cost
        status = "✓ Profitable" if profit_margin > 0 else "✗ Unprofitable"
        print(f"  ${size:,}: cost={total_cost:.1f} bps, margin={profit_margin:.1f} bps → {status}")

    return results


if __name__ == "__main__":
    main()
