#!/usr/bin/env python3
"""
Find liquidity pools for a token across all DEXes using DexScreener API.
Useful for discovering which DEX has the best liquidity for a given token pair.
"""
import argparse
import json
import sys
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

# Known token addresses by chain
TOKEN_ADDRESSES = {
    "wsteth": {
        "base": "0xc1cba3fcea344f92d9239c08c0568f6f2f0ee452",
        "arbitrum": "0x5979d7b546e38e414f7e9822514be443a4800529",
        "ethereum": "0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0",
    },
    "weth": {
        "base": "0x4200000000000000000000000000000000000006",
        "arbitrum": "0x82af49447d8a07e3bd95bd0d56f35241523fbab1",
        "ethereum": "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",
    },
    "usdc": {
        "base": "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913",
        "arbitrum": "0xaf88d065e77c8cc2239327c5edb3a432268e5831",
        "ethereum": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
    },
}

# Chain ID mapping for DexScreener
CHAIN_IDS = {
    "base": "base",
    "arbitrum": "arbitrum",
    "ethereum": "ethereum",
    "mainnet": "ethereum",
}


def fetch_pools(token_address: str) -> list:
    """
    Fetch all pools for a token from DexScreener API.

    Args:
        token_address: Token contract address

    Returns:
        List of pool dictionaries
    """
    url = f"https://api.dexscreener.com/latest/dex/tokens/{token_address}"

    try:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode())
            return data.get("pairs", [])
    except (URLError, HTTPError) as e:
        print(f"Error fetching data: {e}", file=sys.stderr)
        return []


def filter_pools(pools: list, chain: str = None, pair_token: str = None, min_liquidity: float = 0) -> list:
    """
    Filter pools by chain, pair token, and minimum liquidity.
    """
    filtered = []

    for pool in pools:
        # Filter by chain
        if chain and pool.get("chainId", "").lower() != CHAIN_IDS.get(chain, chain).lower():
            continue

        # Filter by pair token (check both base and quote)
        if pair_token:
            base_symbol = pool.get("baseToken", {}).get("symbol", "").lower()
            quote_symbol = pool.get("quoteToken", {}).get("symbol", "").lower()
            pair_lower = pair_token.lower()
            if pair_lower not in [base_symbol, quote_symbol]:
                continue

        # Filter by minimum liquidity
        liquidity = float(pool.get("liquidity", {}).get("usd", 0) or 0)
        if liquidity < min_liquidity:
            continue

        filtered.append(pool)

    # Sort by liquidity descending
    filtered.sort(key=lambda p: float(p.get("liquidity", {}).get("usd", 0) or 0), reverse=True)

    return filtered


def format_number(n: float) -> str:
    """Format number with K/M/B suffixes."""
    if n >= 1_000_000_000:
        return f"${n/1_000_000_000:.2f}B"
    elif n >= 1_000_000:
        return f"${n/1_000_000:.2f}M"
    elif n >= 1_000:
        return f"${n/1_000:.1f}K"
    else:
        return f"${n:.0f}"


def print_pools(pools: list, limit: int = 20):
    """Pretty print pool information."""
    if not pools:
        print("  No pools found")
        return

    print(f"\n{'DEX':<20} {'Pair':<25} {'Liquidity':<12} {'Vol 24h':<12} {'Chain':<10}")
    print("-" * 85)

    for pool in pools[:limit]:
        dex = pool.get("dexId", "unknown")[:18]
        base = pool.get("baseToken", {}).get("symbol", "?")
        quote = pool.get("quoteToken", {}).get("symbol", "?")
        pair = f"{base}/{quote}"[:23]

        liquidity = float(pool.get("liquidity", {}).get("usd", 0) or 0)
        volume = float(pool.get("volume", {}).get("h24", 0) or 0)
        chain = pool.get("chainId", "?")

        print(f"{dex:<20} {pair:<25} {format_number(liquidity):<12} {format_number(volume):<12} {chain:<10}")


def print_pools_markdown(pools: list, limit: int = 20) -> str:
    """Return pools as markdown table."""
    if not pools:
        return "No pools found\n"

    lines = []
    lines.append("| DEX | Pair | Liquidity | Vol 24h | Chain |")
    lines.append("|-----|------|-----------|---------|-------|")

    for pool in pools[:limit]:
        dex = pool.get("dexId", "unknown")
        base = pool.get("baseToken", {}).get("symbol", "?")
        quote = pool.get("quoteToken", {}).get("symbol", "?")
        pair = f"{base}/{quote}"

        liquidity = float(pool.get("liquidity", {}).get("usd", 0) or 0)
        volume = float(pool.get("volume", {}).get("h24", 0) or 0)
        chain = pool.get("chainId", "?")

        lines.append(f"| {dex} | {pair} | {format_number(liquidity)} | {format_number(volume)} | {chain} |")

    return "\n".join(lines)


def get_pool_details(pool: dict) -> dict:
    """Extract key details from a pool."""
    return {
        "dex": pool.get("dexId"),
        "pair": f"{pool.get('baseToken', {}).get('symbol')}/{pool.get('quoteToken', {}).get('symbol')}",
        "liquidity_usd": float(pool.get("liquidity", {}).get("usd", 0) or 0),
        "volume_24h": float(pool.get("volume", {}).get("h24", 0) or 0),
        "chain": pool.get("chainId"),
        "address": pool.get("pairAddress"),
        "url": pool.get("url"),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Find liquidity pools for a token across all DEXes using DexScreener",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Find all wstETH pools on Base
  python find_pools.py --token wsteth --chain base

  # Find wstETH/WETH pools across all chains
  python find_pools.py --token wsteth --pair weth

  # Find pools with minimum $100k liquidity
  python find_pools.py --token wsteth --chain ethereum --min-liquidity 100000

  # Output as markdown
  python find_pools.py --token wsteth --chain base --markdown

  # Use token address directly
  python find_pools.py --token 0xc1cba3fcea344f92d9239c08c0568f6f2f0ee452
        """
    )
    parser.add_argument("--token", type=str, required=True,
                        help="Token symbol (wsteth, weth, usdc) or contract address")
    parser.add_argument("--chain", type=str, choices=["base", "arbitrum", "ethereum", "mainnet"],
                        help="Filter by chain")
    parser.add_argument("--pair", type=str,
                        help="Filter by pair token (e.g., weth, usdc)")
    parser.add_argument("--min-liquidity", type=float, default=0,
                        help="Minimum liquidity in USD (default: 0)")
    parser.add_argument("--limit", type=int, default=20,
                        help="Maximum number of pools to show (default: 20)")
    parser.add_argument("--markdown", action="store_true",
                        help="Output as markdown table")
    parser.add_argument("--json", action="store_true",
                        help="Output as JSON")

    args = parser.parse_args()

    # Resolve token address
    token = args.token.lower()
    if token in TOKEN_ADDRESSES:
        # If chain specified, use that chain's address
        if args.chain:
            chain_key = "ethereum" if args.chain == "mainnet" else args.chain
            if chain_key in TOKEN_ADDRESSES[token]:
                token_address = TOKEN_ADDRESSES[token][chain_key]
            else:
                print(f"Token {token} not available on {args.chain}")
                sys.exit(1)
        else:
            # Fetch from all chains - need to query each address
            all_pools = []
            for chain, address in TOKEN_ADDRESSES[token].items():
                pools = fetch_pools(address)
                all_pools.extend(pools)

            # Remove duplicates by pair address
            seen = set()
            unique_pools = []
            for p in all_pools:
                addr = p.get("pairAddress")
                if addr not in seen:
                    seen.add(addr)
                    unique_pools.append(p)

            filtered = filter_pools(unique_pools, None, args.pair, args.min_liquidity)

            if args.json:
                print(json.dumps([get_pool_details(p) for p in filtered[:args.limit]], indent=2))
            elif args.markdown:
                print(print_pools_markdown(filtered, args.limit))
            else:
                print(f"\nAll chains - {token.upper()} pools")
                print_pools(filtered, args.limit)

            sys.exit(0)
    else:
        token_address = token  # Assume it's an address

    # Fetch and filter pools
    pools = fetch_pools(token_address)
    chain_filter = "ethereum" if args.chain == "mainnet" else args.chain
    filtered = filter_pools(pools, chain_filter, args.pair, args.min_liquidity)

    # Output
    if args.json:
        print(json.dumps([get_pool_details(p) for p in filtered[:args.limit]], indent=2))
    elif args.markdown:
        print(print_pools_markdown(filtered, args.limit))
    else:
        chain_str = args.chain.upper() if args.chain else "All chains"
        print(f"\n{chain_str} - {args.token.upper()} pools")
        print_pools(filtered, args.limit)


if __name__ == "__main__":
    main()
