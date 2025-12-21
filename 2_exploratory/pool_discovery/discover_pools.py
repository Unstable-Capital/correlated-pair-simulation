#!/usr/bin/env python3
"""
Discover all Uniswap V3 and V4 pools for a given token across multiple chains.
Useful for finding alternative pools with different fee tiers or more liquidity.
"""
import os
import argparse
import requests
import sys

# API key for The Graph
API_KEY = os.environ['THE_GRAPH_API_KEY']

# Subgraph URLs by chain and version
SUBGRAPH_URLS = {
    "v3": {
        "base": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/HMuAwufqZ1YCRmzL2SfHTVkzZovC9VL2UAKhjvRqKiR1",
        "arbitrum": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/FbCGRftH4a3yZugY7TnbYgPJVEv2LvMT6oF1fxPe9aJM",
        "mainnet": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/5zvR82QoaXYFyDEKLZ9t6v9adgnptxYpKpSbxtgVENFV",
    },
    "v4": {
        # V4 subgraphs - relatively new, may have limited data
        "mainnet": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/DiYPVdygkfjDWhbxGSqAQxwBKmfKnkWQojqeM2rkLb3G",
        "arbitrum": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/G5TsTKNi8yhPSV7kycaE23oWbqv9zzNqR49FoEQjzq1r",
        # Base V4 subgraph exists but has no allocations yet
        # "base": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/2L6yxqUZ7dT6GWoTy9qxNBkf9kEk65me3XPMvbGsmJUZ",
    },
}

# Known token addresses by chain
TOKEN_ADDRESSES = {
    "wsteth": {
        "base": "0xc1cba3fcea344f92d9239c08c0568f6f2f0ee452",
        "arbitrum": "0x5979d7b546e38e414f7e9822514be443a4800529",
        "mainnet": "0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0",
    },
    "weth": {
        "base": "0x4200000000000000000000000000000000000006",
        "arbitrum": "0x82af49447d8a07e3bd95bd0d56f35241523fbab1",
        "mainnet": "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",
    },
    "usdc": {
        "base": "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913",
        "arbitrum": "0xaf88d065e77c8cc2239327c5edb3a432268e5831",
        "mainnet": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
    },
}


def discover_pools(token_address: str, chain: str, min_tvl: float = 0, version: str = "v3") -> list:
    """
    Discover all pools containing a given token on a specific chain.

    Args:
        token_address: Token contract address (lowercase)
        chain: Chain name (base, arbitrum, mainnet)
        min_tvl: Minimum TVL filter in USD
        version: Uniswap version ("v3" or "v4")

    Returns:
        List of pool dictionaries with version field added
    """
    if version not in SUBGRAPH_URLS:
        raise ValueError(f"Unknown version: {version}. Available: {list(SUBGRAPH_URLS.keys())}")

    if chain not in SUBGRAPH_URLS[version]:
        return []  # Chain not available for this version

    query = """
    query($token: String!) {
      pools(first: 50, orderBy: totalValueLockedUSD, orderDirection: desc,
            where: {or: [{token0: $token}, {token1: $token}]}) {
        id
        token0 { symbol id }
        token1 { symbol id }
        feeTier
        totalValueLockedUSD
        volumeUSD
        txCount
      }
    }
    """

    url = SUBGRAPH_URLS[version][chain]
    try:
        response = requests.post(url, json={"query": query, "variables": {"token": token_address.lower()}}, timeout=60)
        data = response.json()

        if "errors" in data:
            # Handle subgraph not found or no allocations
            if any("subgraph not found" in str(e) or "no allocations" in str(e) for e in data.get("errors", [])):
                return []
            raise Exception(f"GraphQL error: {data['errors']}")

        pools = data.get("data", {}).get("pools", [])

        # Add version info to each pool
        for pool in pools:
            pool["version"] = version

        # Filter by min TVL
        if min_tvl > 0:
            pools = [p for p in pools if float(p.get("totalValueLockedUSD", 0)) >= min_tvl]

        return pools
    except requests.exceptions.Timeout:
        return []


def discover_all_versions(token_address: str, chain: str, min_tvl: float = 0) -> list:
    """
    Discover pools across all Uniswap versions for a given token.

    Returns combined list of pools from V3 and V4.
    """
    all_pools = []
    for version in SUBGRAPH_URLS.keys():
        pools = discover_pools(token_address, chain, min_tvl, version)
        all_pools.extend(pools)

    # Sort by TVL
    all_pools.sort(key=lambda p: float(p.get("totalValueLockedUSD", 0)), reverse=True)
    return all_pools


def discover_pair_pools(token0_address: str, token1_address: str, chain: str, version: str = None) -> list:
    """
    Discover all pools for a specific token pair on a chain.
    Checks both token orderings.

    Args:
        token0_address: First token contract address
        token1_address: Second token contract address
        chain: Chain name
        version: "v3", "v4", or None for all versions
    """
    if version:
        all_pools = discover_pools(token0_address, chain, version=version)
    else:
        all_pools = discover_all_versions(token0_address, chain)

    # Filter to only pools containing both tokens
    t0 = token0_address.lower()
    t1 = token1_address.lower()

    pair_pools = []
    for pool in all_pools:
        pool_t0 = pool["token0"]["id"].lower()
        pool_t1 = pool["token1"]["id"].lower()

        if (pool_t0 == t0 and pool_t1 == t1) or (pool_t0 == t1 and pool_t1 == t0):
            pair_pools.append(pool)

    return pair_pools


def print_pools(pools: list, chain: str):
    """Pretty print pool information."""
    if not pools:
        print("  No pools found")
        return

    print(f"\n{'Ver':<4} {'Pair':<22} {'Fee':<8} {'TVL (USD)':<15} {'Volume (USD)':<18} {'Pool ID'}")
    print("-" * 95)

    for pool in pools:
        t0 = pool['token0']['symbol']
        t1 = pool['token1']['symbol']
        pair = f"{t0}/{t1}"
        fee = int(pool['feeTier']) / 10000
        tvl = float(pool.get('totalValueLockedUSD', 0))
        vol = float(pool.get('volumeUSD', 0))
        version = pool.get('version', 'v3').upper()
        pool_id = pool['id'][:20] + "..."

        print(f"{version:<4} {pair:<22} {fee:.2f}%    ${tvl:>12,.0f}   ${vol:>15,.0f}   {pool_id}")


def get_available_chains():
    """Get list of all chains available across V3 and V4."""
    chains = set()
    for version in SUBGRAPH_URLS.values():
        chains.update(version.keys())
    return sorted(chains)


def main():
    available_chains = get_available_chains()

    parser = argparse.ArgumentParser(
        description="Discover Uniswap V3 and V4 pools for a token or token pair",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Find all wstETH pools on Base (V3 + V4)
  python discover_pools.py --token wsteth --chain base

  # Find wstETH/WETH pools on all chains
  python discover_pools.py --token wsteth --pair weth --all-chains

  # Find only V4 pools
  python discover_pools.py --token wsteth --chain mainnet --version v4

  # Find pools by token address
  python discover_pools.py --token 0xc1cba3fcea344f92d9239c08c0568f6f2f0ee452 --chain base

  # Filter by minimum TVL
  python discover_pools.py --token wsteth --chain mainnet --min-tvl 10000
        """
    )
    parser.add_argument("--token", type=str, required=True,
                        help="Token symbol (wsteth, weth, usdc) or contract address")
    parser.add_argument("--pair", type=str,
                        help="Optional: second token to find specific pair pools")
    parser.add_argument("--chain", type=str, choices=available_chains,
                        help="Chain to search (base, arbitrum, mainnet)")
    parser.add_argument("--all-chains", action="store_true",
                        help="Search all chains")
    parser.add_argument("--version", type=str, choices=["v3", "v4"],
                        help="Filter by Uniswap version (default: both)")
    parser.add_argument("--min-tvl", type=float, default=0,
                        help="Minimum TVL in USD (default: 0)")

    args = parser.parse_args()

    if not args.chain and not args.all_chains:
        parser.error("Either --chain or --all-chains is required")

    chains = available_chains if args.all_chains else [args.chain]

    for chain in chains:
        version_str = f"V{args.version[1:]}" if args.version else "V3 + V4"
        print(f"\n{'=' * 80}")
        print(f"{chain.upper()} - Uniswap {version_str}")
        print(f"{'=' * 80}")

        # Resolve token address
        token = args.token.lower()
        if token in TOKEN_ADDRESSES:
            if chain in TOKEN_ADDRESSES[token]:
                token_address = TOKEN_ADDRESSES[token][chain]
            else:
                print(f"  Token {token} not available on {chain}")
                continue
        else:
            token_address = token  # Assume it's an address

        try:
            if args.pair:
                # Find specific pair
                pair_token = args.pair.lower()
                if pair_token in TOKEN_ADDRESSES:
                    if chain in TOKEN_ADDRESSES[pair_token]:
                        pair_address = TOKEN_ADDRESSES[pair_token][chain]
                    else:
                        print(f"  Token {pair_token} not available on {chain}")
                        continue
                else:
                    pair_address = pair_token

                pools = discover_pair_pools(token_address, pair_address, chain, args.version)
            else:
                if args.version:
                    pools = discover_pools(token_address, chain, args.min_tvl, args.version)
                else:
                    pools = discover_all_versions(token_address, chain, args.min_tvl)

            print_pools(pools, chain)

        except Exception as e:
            print(f"  Error: {e}")


if __name__ == "__main__":
    main()
