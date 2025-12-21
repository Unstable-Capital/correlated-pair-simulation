#!/usr/bin/env python3
"""
Discover wstETH/ETH liquidity across all major DEX protocols on Ethereum mainnet.

Protocols covered:
- Uniswap V3 / V4
- Curve
- Balancer V2
- Maverick
"""
import os
import json
import urllib.request
import ssl
from datetime import datetime

# API key for The Graph
API_KEY = os.environ['THE_GRAPH_API_KEY']

# Token addresses on mainnet
WSTETH = "0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0"
WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"
STETH = "0xae7ab96520de3a18e5e111b5eaab095312d7fe84"
ETH = "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"

# Subgraph URLs
SUBGRAPHS = {
    "uniswap_v3": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/5zvR82QoaXYFyDEKLZ9t6v9adgnptxYpKpSbxtgVENFV",
    "uniswap_v4": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/DiYPVdygkfjDWhbxGSqAQxwBKmfKnkWQojqeM2rkLb3G",
    "curve": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/FYBqfyKchhAGNdcrLZYJDCfu3ypRH3NvtvJmBH6ep6EH",
    "balancer_v2": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/C4ayEZP2yTXRAB8vSaTrgN4m9anTe9Mdm2ViyiAuV9TV",
}


def make_request(url: str, data: dict = None, timeout: int = 30) -> dict:
    """Make HTTP request and return JSON response"""
    ctx = ssl.create_default_context()
    headers = {
        'User-Agent': 'Mozilla/5.0',
        'Accept': 'application/json',
        'Content-Type': 'application/json'
    }

    body = json.dumps(data).encode('utf-8') if data else None
    req = urllib.request.Request(url, data=body, headers=headers, method="POST" if body else "GET")

    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as response:
            return json.loads(response.read().decode('utf-8'))
    except Exception as e:
        return {"error": str(e)}


def query_uniswap_v3() -> list:
    """Query Uniswap V3 pools containing wstETH"""
    query = """
    query {
      pools(first: 20, orderBy: totalValueLockedUSD, orderDirection: desc,
            where: {or: [{token0: "%s"}, {token1: "%s"}]}) {
        id
        token0 { symbol id }
        token1 { symbol id }
        feeTier
        totalValueLockedUSD
        volumeUSD
        liquidity
      }
    }
    """ % (WSTETH, WSTETH)

    result = make_request(SUBGRAPHS["uniswap_v3"], {"query": query})

    if "error" in result or "errors" in result:
        print(f"  Uniswap V3 error: {result.get('error') or result.get('errors')}")
        return []

    pools = result.get("data", {}).get("pools", [])

    # Add protocol info
    for pool in pools:
        pool["protocol"] = "Uniswap V3"
        pool["fee_pct"] = int(pool.get("feeTier", 0)) / 10000

    return pools


def query_uniswap_v4() -> list:
    """Query Uniswap V4 pools containing wstETH"""
    query = """
    query {
      pools(first: 20, orderBy: totalValueLockedUSD, orderDirection: desc,
            where: {or: [{token0: "%s"}, {token1: "%s"}]}) {
        id
        token0 { symbol id }
        token1 { symbol id }
        feeTier
        totalValueLockedUSD
        volumeUSD
      }
    }
    """ % (WSTETH, WSTETH)

    result = make_request(SUBGRAPHS["uniswap_v4"], {"query": query})

    if "error" in result or "errors" in result:
        print(f"  Uniswap V4 error: {result.get('error') or result.get('errors')}")
        return []

    pools = result.get("data", {}).get("pools", [])

    for pool in pools:
        pool["protocol"] = "Uniswap V4"
        pool["fee_pct"] = int(pool.get("feeTier", 0)) / 10000

    return pools


def query_curve() -> list:
    """Query Curve pools containing wstETH or stETH"""
    # Curve uses different token representation
    query = """
    query {
      pools(first: 50, orderBy: tvlUSD, orderDirection: desc) {
        id
        name
        symbol
        coins {
          token {
            symbol
            address
          }
        }
        tvlUSD
        volumeUSD
        fee
      }
    }
    """

    result = make_request(SUBGRAPHS["curve"], {"query": query})

    if "error" in result or "errors" in result:
        print(f"  Curve error: {result.get('error') or result.get('errors')}")
        return []

    all_pools = result.get("data", {}).get("pools", [])

    # Filter to pools containing wstETH or stETH
    wsteth_pools = []
    for pool in all_pools:
        coins = pool.get("coins", [])
        coin_addresses = [c.get("token", {}).get("address", "").lower() for c in coins]
        coin_symbols = [c.get("token", {}).get("symbol", "") for c in coins]

        if WSTETH.lower() in coin_addresses or STETH.lower() in coin_addresses:
            pool["protocol"] = "Curve"
            pool["token0"] = {"symbol": coin_symbols[0] if coin_symbols else "?"}
            pool["token1"] = {"symbol": coin_symbols[1] if len(coin_symbols) > 1 else "?"}
            pool["totalValueLockedUSD"] = pool.get("tvlUSD", "0")
            pool["fee_pct"] = float(pool.get("fee", 0)) * 100  # Curve fee is decimal
            wsteth_pools.append(pool)

    return wsteth_pools


def query_balancer() -> list:
    """Query Balancer V2 pools containing wstETH"""
    query = """
    query {
      pools(first: 20, orderBy: totalLiquidity, orderDirection: desc,
            where: {tokensList_contains: ["%s"]}) {
        id
        name
        poolType
        tokens {
          symbol
          address
        }
        totalLiquidity
        totalSwapVolume
        swapFee
      }
    }
    """ % WSTETH

    result = make_request(SUBGRAPHS["balancer_v2"], {"query": query})

    if "error" in result or "errors" in result:
        print(f"  Balancer error: {result.get('error') or result.get('errors')}")
        return []

    pools = result.get("data", {}).get("pools", [])

    for pool in pools:
        tokens = pool.get("tokens", [])
        pool["protocol"] = f"Balancer ({pool.get('poolType', 'V2')})"
        pool["token0"] = {"symbol": tokens[0]["symbol"] if tokens else "?"}
        pool["token1"] = {"symbol": tokens[1]["symbol"] if len(tokens) > 1 else "?"}
        pool["totalValueLockedUSD"] = pool.get("totalLiquidity", "0")
        pool["volumeUSD"] = pool.get("totalSwapVolume", "0")
        pool["fee_pct"] = float(pool.get("swapFee", 0)) * 100

    return pools


def query_defi_llama() -> list:
    """Query DeFiLlama for additional protocol data"""
    # DeFiLlama API for wstETH pools
    url = "https://yields.llama.fi/pools"

    result = make_request(url)

    if "error" in result:
        print(f"  DeFiLlama error: {result['error']}")
        return []

    pools = result.get("data", [])

    # Filter to wstETH pools on mainnet
    wsteth_pools = []
    for pool in pools:
        if pool.get("chain") != "Ethereum":
            continue
        symbol = pool.get("symbol", "").upper()
        if "WSTETH" in symbol or "STETH" in symbol:
            # Only include pools with meaningful TVL
            tvl = pool.get("tvlUsd", 0)
            if tvl > 10000:
                wsteth_pools.append({
                    "protocol": pool.get("project", "Unknown"),
                    "name": pool.get("symbol", ""),
                    "totalValueLockedUSD": str(tvl),
                    "apy": pool.get("apy", 0),
                    "pool_id": pool.get("pool", ""),
                })

    # Sort by TVL
    wsteth_pools.sort(key=lambda p: float(p.get("totalValueLockedUSD", 0)), reverse=True)

    return wsteth_pools[:20]  # Top 20


def print_results(all_pools: list):
    """Print formatted results"""
    print("\n" + "=" * 100)
    print("wstETH/ETH LIQUIDITY ON ETHEREUM MAINNET")
    print("=" * 100)

    # Sort all pools by TVL
    all_pools.sort(key=lambda p: float(p.get("totalValueLockedUSD", 0)), reverse=True)

    print(f"\n{'Protocol':<25} {'Pair':<20} {'Fee':<8} {'TVL (USD)':<18} {'Volume (USD)':<18}")
    print("-" * 100)

    total_tvl = 0
    for pool in all_pools[:30]:  # Top 30
        protocol = pool.get("protocol", "Unknown")[:24]

        # Get pair name
        t0 = pool.get("token0", {}).get("symbol", "?")
        t1 = pool.get("token1", {}).get("symbol", "?")
        if pool.get("name"):
            pair = pool["name"][:19]
        else:
            pair = f"{t0}/{t1}"[:19]

        fee = pool.get("fee_pct", 0)
        tvl = float(pool.get("totalValueLockedUSD", 0))
        vol = float(pool.get("volumeUSD", 0))

        total_tvl += tvl

        print(f"{protocol:<25} {pair:<20} {fee:>6.2f}%  ${tvl:>15,.0f}   ${vol:>15,.0f}")

    print("-" * 100)
    print(f"{'TOTAL':<46} ${total_tvl:>15,.0f}")


def generate_markdown(all_pools: list) -> str:
    """Generate markdown summary"""
    md = []
    md.append("# wstETH/ETH Liquidity on Ethereum Mainnet")
    md.append("")
    md.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    md.append("")

    # Sort by TVL
    all_pools.sort(key=lambda p: float(p.get("totalValueLockedUSD", 0)), reverse=True)

    # Summary table
    md.append("## Top Pools by TVL")
    md.append("")
    md.append("| Rank | Protocol | Pair | Fee | TVL (USD) | Volume (USD) |")
    md.append("|------|----------|------|-----|-----------|--------------|")

    total_tvl = 0
    for i, pool in enumerate(all_pools[:20], 1):
        protocol = pool.get("protocol", "Unknown")
        t0 = pool.get("token0", {}).get("symbol", "?")
        t1 = pool.get("token1", {}).get("symbol", "?")
        pair = pool.get("name", f"{t0}/{t1}")
        fee = pool.get("fee_pct", 0)
        tvl = float(pool.get("totalValueLockedUSD", 0))
        vol = float(pool.get("volumeUSD", 0))
        total_tvl += tvl

        md.append(f"| {i} | {protocol} | {pair} | {fee:.2f}% | ${tvl:,.0f} | ${vol:,.0f} |")

    md.append("")
    md.append(f"**Total TVL across top pools: ${total_tvl:,.0f}**")
    md.append("")

    # Group by protocol
    md.append("## By Protocol")
    md.append("")

    protocols = {}
    for pool in all_pools:
        proto = pool.get("protocol", "Unknown").split(" ")[0]  # Get base protocol name
        if proto not in protocols:
            protocols[proto] = []
        protocols[proto].append(pool)

    for proto, pools in sorted(protocols.items(), key=lambda x: sum(float(p.get("totalValueLockedUSD", 0)) for p in x[1]), reverse=True):
        proto_tvl = sum(float(p.get("totalValueLockedUSD", 0)) for p in pools)
        md.append(f"### {proto} (${proto_tvl:,.0f} total)")
        md.append("")
        md.append("| Pair | Fee | TVL | Volume |")
        md.append("|------|-----|-----|--------|")

        for pool in sorted(pools, key=lambda p: float(p.get("totalValueLockedUSD", 0)), reverse=True)[:5]:
            t0 = pool.get("token0", {}).get("symbol", "?")
            t1 = pool.get("token1", {}).get("symbol", "?")
            pair = pool.get("name", f"{t0}/{t1}")
            fee = pool.get("fee_pct", 0)
            tvl = float(pool.get("totalValueLockedUSD", 0))
            vol = float(pool.get("volumeUSD", 0))
            md.append(f"| {pair} | {fee:.2f}% | ${tvl:,.0f} | ${vol:,.0f} |")

        md.append("")

    # Recommendations
    md.append("## Recommendations")
    md.append("")

    # Find best pool for each size
    if all_pools:
        best = all_pools[0]
        md.append(f"**Best liquidity**: {best.get('protocol')} - {best.get('name', 'wstETH/WETH')} with ${float(best.get('totalValueLockedUSD', 0)):,.0f} TVL")

    md.append("")
    md.append("### Trade Size Guidelines")
    md.append("")
    md.append("| Trade Size | Recommended Pool | Expected Impact |")
    md.append("|------------|------------------|-----------------|")

    if all_pools:
        top_tvl = float(all_pools[0].get("totalValueLockedUSD", 0))
        md.append(f"| $1,000 | Top pool | <{100000/top_tvl:.2f} bps |")
        md.append(f"| $10,000 | Top pool | <{1000000/top_tvl:.2f} bps |")
        md.append(f"| $100,000 | Split across pools | <{10000000/top_tvl:.2f} bps |")

    md.append("")

    return "\n".join(md)


def main():
    print("Discovering wstETH/ETH liquidity on Ethereum mainnet...")
    print("Querying multiple DEX protocols...\n")

    all_pools = []

    # Query each protocol
    print("Querying Uniswap V3...")
    all_pools.extend(query_uniswap_v3())

    print("Querying Uniswap V4...")
    all_pools.extend(query_uniswap_v4())

    print("Querying Curve...")
    all_pools.extend(query_curve())

    print("Querying Balancer...")
    all_pools.extend(query_balancer())

    # Print results
    print_results(all_pools)

    # Generate and save markdown
    md = generate_markdown(all_pools)
    output_path = "2_exploratory/pool_discovery/wsteth_liquidity.md"
    with open(output_path, "w") as f:
        f.write(md)
    print(f"\nResults saved to: {output_path}")

    return all_pools


if __name__ == "__main__":
    main()
