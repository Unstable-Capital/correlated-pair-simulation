#!/usr/bin/env python3
"""
Aggregator Price Impact Study

Estimates price impact of different trade sizes by querying DEX aggregator APIs.
Compares quotes from KyberSwap, Odos, and ParaSwap to find the best execution.

Usage:
    python price_impact_study.py \
        --amounts "1,10,100,1000" \
        --chains "base,arbitrum" \
        --from-token WETH \
        --to-token USDC \
        --slippage "0.3,0.5,1.0" \
        --rate-limit 2

Output: Price impact summary showing how execution price degrades with trade size.
"""

import argparse
import json
import time
import urllib.request
import urllib.error
import ssl
from dataclasses import dataclass
from typing import Optional
from decimal import Decimal
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Chain ID mapping
CHAIN_IDS = {
    "ethereum": 1,
    "mainnet": 1,
    "bsc": 56,
    "polygon": 137,
    "arbitrum": 42161,
    "optimism": 10,
    "base": 8453,
    "avalanche": 43114,
    "avax": 43114,
    "fantom": 250,
    "zksync": 324,
    "linea": 59144,
    "scroll": 534352,
    "sonic": 146,
}

# KyberSwap chain name mapping
KYBER_CHAIN_NAMES = {
    "ethereum": "ethereum",
    "mainnet": "ethereum",
    "bsc": "bsc",
    "polygon": "polygon",
    "arbitrum": "arbitrum",
    "optimism": "optimism",
    "base": "base",
    "avalanche": "avalanche",
    "avax": "avalanche",
    "fantom": "fantom",
    "zksync": "zksync",
    "linea": "linea",
    "scroll": "scroll",
    "sonic": "sonic",
}

# ParaSwap chain ID mapping
PARASWAP_CHAIN_IDS = {
    "ethereum": 1,
    "mainnet": 1,
    "bsc": 56,
    "polygon": 137,
    "arbitrum": 42161,
    "optimism": 10,
    "base": 8453,
    "avalanche": 43114,
    "avax": 43114,
    "fantom": 250,
}

# Common token addresses by chain
TOKEN_ADDRESSES = {
    "base": {
        "WETH": "0x4200000000000000000000000000000000000006",
        "ETH": "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        "USDC": "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",
        "USDbC": "0xd9aAEc86B65D86f6A7B5B1b0c42FFA531710b6CA",
        "wstETH": "0xc1CBa3fCea344f92D9239c08C0568f6F2F0ee452",
        "cbETH": "0x2Ae3F1Ec7F1F5012CFEab0185bfc7aa3cf0DEc22",
        "DAI": "0x50c5725949A6F0c72E6C4a641F24049A917DB0Cb",
    },
    "ethereum": {
        "WETH": "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",
        "ETH": "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        "USDC": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
        "USDT": "0xdAC17F958D2ee523a2206206994597C13D831ec7",
        "wstETH": "0x7f39C581F595B53c5cb19bD0b3f8dA6c935E2Ca0",
        "stETH": "0xae7ab96520DE3A18E5e111B5EaAb095312D7fE84",
        "DAI": "0x6B175474E89094C44Da98b954EescdeCB5BE3830",
    },
    "mainnet": {
        "WETH": "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",
        "ETH": "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        "USDC": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
        "USDT": "0xdAC17F958D2ee523a2206206994597C13D831ec7",
        "wstETH": "0x7f39C581F595B53c5cb19bD0b3f8dA6c935E2Ca0",
        "stETH": "0xae7ab96520DE3A18E5e111B5EaAb095312D7fE84",
        "DAI": "0x6B175474E89094C44Da98b954EescdeCB5BE3830",
    },
    "arbitrum": {
        "WETH": "0x82aF49447D8a07e3bd95BD0d56f35241523fBab1",
        "ETH": "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        "USDC": "0xaf88d065e77c8cC2239327C5EDb3A432268e5831",
        "USDC.e": "0xFF970A61A04b1cA14834A43f5dE4533eBDDB5CC8",
        "USDT": "0xFd086bC7CD5C481DCC9C85ebE478A1C0b69FCbb9",
        "wstETH": "0x5979D7b546E38E414F7E9822514be443A4800529",
        "DAI": "0xDA10009cBd5D07dd0CeCc66161FC93D7c9000da1",
    },
    "optimism": {
        "WETH": "0x4200000000000000000000000000000000000006",
        "ETH": "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        "USDC": "0x0b2C639c533813f4Aa9D7837CAf62653d097Ff85",
        "USDC.e": "0x7F5c764cBc14f9669B88837ca1490cCa17c31607",
        "wstETH": "0x1F32b1c2345538c0c6f582fCB022739c4A194Ebb",
        "DAI": "0xDA10009cBd5D07dd0CeCc66161FC93D7c9000da1",
    },
    "polygon": {
        "WETH": "0x7ceB23fD6bC0adD59E62ac25578270cFf1b9f619",
        "MATIC": "0xeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        "WMATIC": "0x0d500B1d8E8eF31E21C99d1Db9A6444d3ADf1270",
        "USDC": "0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359",
        "USDC.e": "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174",
        "USDT": "0xc2132D05D31c914a87C6611C10748AEb04B58e8F",
        "wstETH": "0x03b54A6e9a984069379fae1a4fC4dBAE93B3bCCD",
        "DAI": "0x8f3Cf7ad23Cd3CaDbD9735AFf958023239c6A063",
    },
}

# Token decimals (most common)
TOKEN_DECIMALS = {
    "WETH": 18,
    "ETH": 18,
    "wstETH": 18,
    "stETH": 18,
    "cbETH": 18,
    "USDC": 6,
    "USDC.e": 6,
    "USDbC": 6,
    "USDT": 6,
    "DAI": 18,
    "MATIC": 18,
    "WMATIC": 18,
}


@dataclass
class Quote:
    """Represents a quote from an aggregator"""
    aggregator: str
    chain: str
    from_token: str
    to_token: str
    amount_in: int  # wei
    amount_out: int  # wei
    estimated_gas: int
    success: bool
    error: Optional[str] = None
    slippage: float = 0.3


@dataclass
class PriceImpactResult:
    """Price impact calculation result"""
    chain: str
    from_token: str
    to_token: str
    amount_tokens: float
    best_aggregator: str
    best_price: float  # output per input
    reference_price: float  # from smallest trade
    price_impact_pct: float
    all_quotes: list


class RateLimiter:
    """Thread-safe rate limiter for API calls"""
    def __init__(self, requests_per_second: float):
        self.min_interval = 1.0 / requests_per_second if requests_per_second > 0 else 0
        self.last_request_time = 0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            if self.min_interval > 0:
                elapsed = time.time() - self.last_request_time
                if elapsed < self.min_interval:
                    time.sleep(self.min_interval - elapsed)
            self.last_request_time = time.time()


def make_request(url: str, method: str = "GET", data: dict = None, headers: dict = None, timeout: int = 30) -> tuple[int, dict]:
    """Make HTTP request and return status code and JSON response"""
    ctx = ssl.create_default_context()

    # Default headers that mimic axios/browser behavior
    default_headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'application/json, text/plain, */*',
        'Accept-Language': 'en-US,en;q=0.9',
    }

    if headers is None:
        headers = {}

    # Merge default headers with provided headers
    final_headers = {**default_headers, **headers}

    if data is not None:
        data = json.dumps(data).encode('utf-8')
        final_headers['Content-Type'] = 'application/json'

    req = urllib.request.Request(url, data=data, headers=final_headers, method=method)

    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as response:
            body = response.read().decode('utf-8')
            return response.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode('utf-8') if e.fp else ""
        try:
            return e.code, json.loads(body) if body else {"error": str(e)}
        except json.JSONDecodeError:
            return e.code, {"error": body[:200]}
    except urllib.error.URLError as e:
        return 0, {"error": str(e)}
    except Exception as e:
        return 0, {"error": str(e)}


def get_kyberswap_quote(
    chain: str,
    from_token: str,
    to_token: str,
    amount: int,
    slippage: float,
    rate_limiter: RateLimiter
) -> Quote:
    """Get quote from KyberSwap API"""
    rate_limiter.wait()

    kyber_chain = KYBER_CHAIN_NAMES.get(chain)
    if not kyber_chain:
        return Quote(
            aggregator="KyberSwap",
            chain=chain,
            from_token=from_token,
            to_token=to_token,
            amount_in=amount,
            amount_out=0,
            estimated_gas=0,
            success=False,
            error=f"Chain {chain} not supported by KyberSwap"
        )

    url = f"https://aggregator-api.kyberswap.com/{kyber_chain}/api/v1/routes?tokenIn={from_token}&tokenOut={to_token}&amountIn={amount}&gasInclude=true"
    headers = {"x-client-id": "price-impact-study"}

    try:
        status, data = make_request(url, headers=headers)

        if status != 200:
            return Quote(
                aggregator="KyberSwap",
                chain=chain,
                from_token=from_token,
                to_token=to_token,
                amount_in=amount,
                amount_out=0,
                estimated_gas=0,
                success=False,
                error=f"HTTP {status}: {data.get('error', data.get('message', 'Unknown error'))[:100]}"
            )

        if not data.get("data", {}).get("routeSummary"):
            return Quote(
                aggregator="KyberSwap",
                chain=chain,
                from_token=from_token,
                to_token=to_token,
                amount_in=amount,
                amount_out=0,
                estimated_gas=0,
                success=False,
                error=data.get("message", "No route found")
            )

        route = data["data"]["routeSummary"]
        return Quote(
            aggregator="KyberSwap",
            chain=chain,
            from_token=from_token,
            to_token=to_token,
            amount_in=amount,
            amount_out=int(route.get("amountOut", 0)),
            estimated_gas=int(route.get("gas", 0)),
            success=True,
            slippage=slippage
        )
    except Exception as e:
        return Quote(
            aggregator="KyberSwap",
            chain=chain,
            from_token=from_token,
            to_token=to_token,
            amount_in=amount,
            amount_out=0,
            estimated_gas=0,
            success=False,
            error=str(e)
        )


def get_odos_quote(
    chain: str,
    from_token: str,
    to_token: str,
    amount: int,
    slippage: float,
    rate_limiter: RateLimiter
) -> Quote:
    """Get quote from Odos API"""
    rate_limiter.wait()

    chain_id = CHAIN_IDS.get(chain)
    if not chain_id:
        return Quote(
            aggregator="Odos",
            chain=chain,
            from_token=from_token,
            to_token=to_token,
            amount_in=amount,
            amount_out=0,
            estimated_gas=0,
            success=False,
            error=f"Chain {chain} not supported by Odos"
        )

    url = "https://api.odos.xyz/sor/quote/v2"
    payload = {
        "chainId": chain_id,
        "inputTokens": [{"tokenAddress": from_token, "amount": str(amount)}],
        "outputTokens": [{"tokenAddress": to_token, "proportion": 1}],
        "slippageLimitPercent": slippage,
        "referralCode": 2101375859,
        "disableRFQs": True,
        "compact": True
    }

    try:
        status, data = make_request(url, method="POST", data=payload)

        if status != 200:
            return Quote(
                aggregator="Odos",
                chain=chain,
                from_token=from_token,
                to_token=to_token,
                amount_in=amount,
                amount_out=0,
                estimated_gas=0,
                success=False,
                error=f"HTTP {status}: {data.get('error', data.get('message', 'Unknown error'))[:100]}"
            )

        if not data.get("outAmounts") or len(data["outAmounts"]) == 0:
            return Quote(
                aggregator="Odos",
                chain=chain,
                from_token=from_token,
                to_token=to_token,
                amount_in=amount,
                amount_out=0,
                estimated_gas=0,
                success=False,
                error=data.get("message", "No route found")
            )

        return Quote(
            aggregator="Odos",
            chain=chain,
            from_token=from_token,
            to_token=to_token,
            amount_in=amount,
            amount_out=int(data["outAmounts"][0]),
            estimated_gas=int(data.get("gasEstimate", 0)),
            success=True,
            slippage=slippage
        )
    except Exception as e:
        return Quote(
            aggregator="Odos",
            chain=chain,
            from_token=from_token,
            to_token=to_token,
            amount_in=amount,
            amount_out=0,
            estimated_gas=0,
            success=False,
            error=str(e)
        )


def get_paraswap_quote(
    chain: str,
    from_token: str,
    to_token: str,
    amount: int,
    slippage: float,
    from_decimals: int,
    to_decimals: int,
    rate_limiter: RateLimiter
) -> Quote:
    """Get quote from ParaSwap API"""
    rate_limiter.wait()

    chain_id = PARASWAP_CHAIN_IDS.get(chain)
    if not chain_id:
        return Quote(
            aggregator="ParaSwap",
            chain=chain,
            from_token=from_token,
            to_token=to_token,
            amount_in=amount,
            amount_out=0,
            estimated_gas=0,
            success=False,
            error=f"Chain {chain} not supported by ParaSwap"
        )

    url = f"https://apiv5.paraswap.io/prices/?srcToken={from_token}&destToken={to_token}&amount={amount}&srcDecimals={from_decimals}&destDecimals={to_decimals}&partner=price-impact-study&side=SELL&network={chain_id}"

    try:
        status, data = make_request(url)

        if status != 200:
            return Quote(
                aggregator="ParaSwap",
                chain=chain,
                from_token=from_token,
                to_token=to_token,
                amount_in=amount,
                amount_out=0,
                estimated_gas=0,
                success=False,
                error=f"HTTP {status}: {data.get('error', data.get('message', 'Unknown error'))[:100]}"
            )

        if not data.get("priceRoute"):
            return Quote(
                aggregator="ParaSwap",
                chain=chain,
                from_token=from_token,
                to_token=to_token,
                amount_in=amount,
                amount_out=0,
                estimated_gas=0,
                success=False,
                error=data.get("error", "No route found")
            )

        route = data["priceRoute"]
        return Quote(
            aggregator="ParaSwap",
            chain=chain,
            from_token=from_token,
            to_token=to_token,
            amount_in=amount,
            amount_out=int(route.get("destAmount", 0)),
            estimated_gas=int(route.get("gasCost", 0)),
            success=True,
            slippage=slippage
        )
    except Exception as e:
        return Quote(
            aggregator="ParaSwap",
            chain=chain,
            from_token=from_token,
            to_token=to_token,
            amount_in=amount,
            amount_out=0,
            estimated_gas=0,
            success=False,
            error=str(e)
        )


def get_all_quotes(
    chain: str,
    from_token_addr: str,
    to_token_addr: str,
    amount: int,
    slippage: float,
    from_decimals: int,
    to_decimals: int,
    rate_limiter: RateLimiter
) -> list:
    """Get quotes from all aggregators sequentially"""
    quotes = []

    # Fetch quotes sequentially to respect rate limit
    kyber_quote = get_kyberswap_quote(
        chain, from_token_addr, to_token_addr, amount, slippage, rate_limiter
    )
    quotes.append(kyber_quote)

    odos_quote = get_odos_quote(
        chain, from_token_addr, to_token_addr, amount, slippage, rate_limiter
    )
    quotes.append(odos_quote)

    paraswap_quote = get_paraswap_quote(
        chain, from_token_addr, to_token_addr, amount, slippage,
        from_decimals, to_decimals, rate_limiter
    )
    quotes.append(paraswap_quote)

    return quotes


def get_quotes_by_provider(
    chain: str,
    from_token_addr: str,
    to_token_addr: str,
    amounts_wei: list,
    slippage: float,
    from_decimals: int,
    to_decimals: int,
    rate_limiter: RateLimiter
) -> dict:
    """
    Get quotes organized by provider, fetching all amounts for each provider
    before moving to the next. This minimizes time drift within each provider's quotes.

    Returns: {provider_name: {amount_wei: Quote}}
    """
    providers = {
        "KyberSwap": lambda amt: get_kyberswap_quote(
            chain, from_token_addr, to_token_addr, amt, slippage, rate_limiter
        ),
        "Odos": lambda amt: get_odos_quote(
            chain, from_token_addr, to_token_addr, amt, slippage, rate_limiter
        ),
        "ParaSwap": lambda amt: get_paraswap_quote(
            chain, from_token_addr, to_token_addr, amt, slippage,
            from_decimals, to_decimals, rate_limiter
        ),
    }

    quotes_by_provider = {}

    for provider_name, get_quote_fn in providers.items():
        quotes_by_provider[provider_name] = {}
        for amount_wei in amounts_wei:
            quote = get_quote_fn(amount_wei)
            quotes_by_provider[provider_name][amount_wei] = quote

    return quotes_by_provider


def resolve_token_address(token: str, chain: str) -> tuple:
    """Resolve token symbol to address and decimals"""
    # If it looks like an address, use it directly
    if token.startswith("0x") and len(token) == 42:
        # Try to find decimals from known tokens
        for known_chain in TOKEN_ADDRESSES.values():
            for symbol, addr in known_chain.items():
                if addr.lower() == token.lower():
                    return token, TOKEN_DECIMALS.get(symbol, 18)
        return token, 18

    # Look up by symbol (case-insensitive)
    chain_tokens = TOKEN_ADDRESSES.get(chain, {})
    token_lower = token.lower()
    for symbol, addr in chain_tokens.items():
        if symbol.lower() == token_lower:
            decimals = TOKEN_DECIMALS.get(symbol, 18)
            return addr, decimals

    raise ValueError(f"Unknown token {token} on chain {chain}. Available: {list(chain_tokens.keys())}")


def calculate_price_impact_per_provider(
    quotes_by_provider: dict,
    amounts_tokens: list,
    amounts_wei: list,
    from_decimals: int,
    to_decimals: int
) -> dict:
    """
    Calculate price impact for each provider using its own baseline.

    Each provider's smallest trade rate is its own reference price.
    This ensures apples-to-apples comparison within each provider.

    Returns: {provider_name: {amount_tokens: {"rate": float, "impact_pct": float, "quote": Quote}}}
    """
    results = {}
    smallest_amount_wei = amounts_wei[0]

    for provider_name, quotes_by_amount in quotes_by_provider.items():
        results[provider_name] = {}

        # Get baseline from this provider's smallest trade
        baseline_quote = quotes_by_amount.get(smallest_amount_wei)
        if not baseline_quote or not baseline_quote.success:
            # Provider failed at baseline, skip
            for amount_tokens in amounts_tokens:
                results[provider_name][amount_tokens] = {
                    "rate": None,
                    "impact_pct": None,
                    "quote": None,
                    "error": "Baseline failed"
                }
            continue

        baseline_rate = baseline_quote.amount_out / baseline_quote.amount_in

        for amount_tokens, amount_wei in zip(amounts_tokens, amounts_wei):
            quote = quotes_by_amount.get(amount_wei)

            if not quote or not quote.success:
                results[provider_name][amount_tokens] = {
                    "rate": None,
                    "impact_pct": None,
                    "quote": quote,
                    "error": quote.error if quote else "No quote"
                }
                continue

            current_rate = quote.amount_out / quote.amount_in
            # Price impact: how much worse is current rate vs baseline
            # Positive = worse (getting less output per input)
            impact_pct = ((baseline_rate - current_rate) / baseline_rate) * 100

            results[provider_name][amount_tokens] = {
                "rate": current_rate,
                "impact_pct": impact_pct,
                "quote": quote,
                "baseline_rate": baseline_rate
            }

    return results


def calculate_price_impact(
    quotes_by_amount: dict,
    from_decimals: int,
    to_decimals: int
) -> list:
    """Calculate price impact for each trade size (legacy function for compatibility)"""
    results = []

    # Get sorted amounts
    amounts = sorted(quotes_by_amount.keys())
    if not amounts:
        return results

    # Reference price from smallest trade (best execution)
    smallest_amount = amounts[0]
    smallest_quotes = [q for q in quotes_by_amount[smallest_amount] if q.success]

    if not smallest_quotes:
        print("Warning: No successful quotes for reference price")
        return results

    # Find best quote for reference
    best_ref_quote = max(smallest_quotes, key=lambda q: q.amount_out)
    ref_price = best_ref_quote.amount_out / best_ref_quote.amount_in  # output per input (in wei terms)

    for amount_tokens in amounts:
        quotes = quotes_by_amount[amount_tokens]
        successful_quotes = [q for q in quotes if q.success]

        if not successful_quotes:
            print(f"  No successful quotes for {amount_tokens} tokens")
            continue

        # Find best quote
        best_quote = max(successful_quotes, key=lambda q: q.amount_out)
        current_price = best_quote.amount_out / best_quote.amount_in

        # Calculate price impact
        price_impact_pct = ((ref_price - current_price) / ref_price) * 100

        results.append(PriceImpactResult(
            chain=best_quote.chain,
            from_token=best_quote.from_token,
            to_token=best_quote.to_token,
            amount_tokens=amount_tokens,
            best_aggregator=best_quote.aggregator,
            best_price=current_price,
            reference_price=ref_price,
            price_impact_pct=price_impact_pct,
            all_quotes=quotes
        ))

    return results


def print_summary(
    results: list,
    from_symbol: str,
    to_symbol: str,
    from_decimals: int,
    to_decimals: int,
    chain: str,
    slippage: float
):
    """Print formatted price impact summary"""
    if not results:
        print("No results to display")
        return

    print(f"\n{'='*80}")
    print(f"PRICE IMPACT STUDY: {from_symbol} -> {to_symbol} on {chain.upper()}")
    print(f"Slippage tolerance: {slippage}%")
    print(f"{'='*80}")

    # Header
    print(f"\n{'Amount':>15} | {'Best Agg':>12} | {'Output':>18} | {'Rate':>14} | {'Impact':>10}")
    print("-" * 80)

    for r in results:
        # Format amount in human-readable units
        amount_str = f"{r.amount_tokens:,.4f} {from_symbol}"

        # Format output in human-readable units
        output_tokens = r.best_price * r.amount_tokens * (10**from_decimals) / (10**to_decimals)
        output_str = f"{output_tokens:,.4f} {to_symbol}"

        # Format rate (output per input token)
        rate = r.best_price * (10**from_decimals) / (10**to_decimals)
        rate_str = f"{rate:.6f}"

        # Format impact
        if r.price_impact_pct >= 0:
            impact_str = f"-{r.price_impact_pct:.4f}%"
        else:
            impact_str = f"+{abs(r.price_impact_pct):.4f}%"

        print(f"{amount_str:>15} | {r.best_aggregator:>12} | {output_str:>18} | {rate_str:>14} | {impact_str:>10}")

    # Aggregator comparison
    print(f"\n{'='*80}")
    print("AGGREGATOR COMPARISON BY TRADE SIZE")
    print(f"{'='*80}")

    for r in results:
        print(f"\n{r.amount_tokens:,.4f} {from_symbol}:")
        sorted_quotes = sorted([q for q in r.all_quotes if q.success],
                              key=lambda q: q.amount_out, reverse=True)
        for i, q in enumerate(sorted_quotes):
            output_tokens = q.amount_out / (10**to_decimals)
            rate = (q.amount_out / q.amount_in) * (10**from_decimals) / (10**to_decimals)
            marker = "*" if i == 0 else " "
            print(f"  {marker} {q.aggregator:>12}: {output_tokens:>12.6f} {to_symbol} (rate: {rate:.6f})")

        failed_quotes = [q for q in r.all_quotes if not q.success]
        for q in failed_quotes:
            error_msg = q.error[:50] if q.error else "Unknown error"
            print(f"    {q.aggregator:>12}: FAILED - {error_msg}")


def print_json_output(
    results: list,
    from_symbol: str,
    to_symbol: str,
    from_decimals: int,
    to_decimals: int
):
    """Print results as JSON"""
    output = {
        "from_token": from_symbol,
        "to_token": to_symbol,
        "results": []
    }

    for r in results:
        result_data = {
            "chain": r.chain,
            "amount_tokens": r.amount_tokens,
            "best_aggregator": r.best_aggregator,
            "price_impact_pct": round(r.price_impact_pct, 6),
            "output_tokens": r.best_price * r.amount_tokens * (10**from_decimals) / (10**to_decimals),
            "quotes": []
        }

        for q in r.all_quotes:
            quote_data = {
                "aggregator": q.aggregator,
                "success": q.success,
                "amount_out": q.amount_out if q.success else None,
                "output_tokens": q.amount_out / (10**to_decimals) if q.success else None,
                "estimated_gas": q.estimated_gas if q.success else None,
                "error": q.error
            }
            result_data["quotes"].append(quote_data)

        output["results"].append(result_data)

    print(json.dumps(output, indent=2))


def print_summary_per_provider(
    impact_results: dict,
    from_symbol: str,
    to_symbol: str,
    from_decimals: int,
    to_decimals: int,
    chain: str,
    slippage: float,
    amounts: list
):
    """Print price impact summary with per-provider baselines"""
    print(f"\n{'='*90}")
    print(f"PRICE IMPACT: {from_symbol} -> {to_symbol} on {chain.upper()} (slippage: {slippage}%)")
    print(f"Each provider compared against its OWN 0.1 token baseline")
    print(f"{'='*90}")

    # Header row with amounts
    header = f"{'Provider':<12} | {'Baseline Rate':>14} |"
    for amt in amounts:
        header += f" {amt:>10} |"
    print(header)
    print("-" * 90)

    providers = ["KyberSwap", "Odos", "ParaSwap"]

    for provider in providers:
        if provider not in impact_results:
            continue

        provider_data = impact_results[provider]

        # Get baseline rate
        first_amt = amounts[0]
        if first_amt in provider_data and provider_data[first_amt].get("baseline_rate"):
            baseline = provider_data[first_amt]["baseline_rate"]
            baseline_human = baseline * (10**from_decimals) / (10**to_decimals)
            row = f"{provider:<12} | {baseline_human:>14.8f} |"
        else:
            row = f"{provider:<12} | {'FAILED':>14} |"
            for amt in amounts:
                row += f" {'---':>10} |"
            print(row)
            continue

        # Add impact for each amount
        for amt in amounts:
            if amt in provider_data:
                data = provider_data[amt]
                if data.get("impact_pct") is not None:
                    impact = data["impact_pct"]
                    # Format: positive impact is bad (less output)
                    row += f" {impact:>+9.4f}% |"
                else:
                    row += f" {'FAIL':>10} |"
            else:
                row += f" {'---':>10} |"

        print(row)

    # Summary: best provider at each size
    print(f"\n{'='*90}")
    print("BEST PROVIDER BY SIZE (highest output)")
    print(f"{'='*90}")

    for amt in amounts:
        best_provider = None
        best_rate = 0

        for provider in providers:
            if provider in impact_results and amt in impact_results[provider]:
                data = impact_results[provider][amt]
                if data.get("rate") and data["rate"] > best_rate:
                    best_rate = data["rate"]
                    best_provider = provider

        if best_provider:
            rate_human = best_rate * (10**from_decimals) / (10**to_decimals)
            print(f"  {amt:>8} {from_symbol}: {best_provider:<12} @ {rate_human:.8f}")
        else:
            print(f"  {amt:>8} {from_symbol}: No successful quotes")


def print_json_output_per_provider(
    impact_results: dict,
    from_symbol: str,
    to_symbol: str,
    from_decimals: int,
    to_decimals: int,
    chain: str,
    slippage: float
):
    """Print per-provider results as JSON"""
    output = {
        "chain": chain,
        "from_token": from_symbol,
        "to_token": to_symbol,
        "slippage": slippage,
        "providers": {}
    }

    for provider, amounts_data in impact_results.items():
        output["providers"][provider] = {}

        for amount, data in amounts_data.items():
            if data.get("rate"):
                rate_human = data["rate"] * (10**from_decimals) / (10**to_decimals)
                output["providers"][provider][amount] = {
                    "rate": rate_human,
                    "impact_pct": round(data["impact_pct"], 6) if data.get("impact_pct") is not None else None,
                    "baseline_rate": data.get("baseline_rate", 0) * (10**from_decimals) / (10**to_decimals) if data.get("baseline_rate") else None
                }
            else:
                output["providers"][provider][amount] = {
                    "error": data.get("error", "Failed"),
                    "rate": None,
                    "impact_pct": None
                }

    print(json.dumps(output, indent=2))


def run_study(
    amounts: list,
    chains: list,
    from_token: str,
    to_token: str,
    slippages: list,
    rate_limit: float,
    output_json: bool
):
    """Main study runner"""
    rate_limiter = RateLimiter(rate_limit)

    for chain in chains:
        try:
            from_addr, from_decimals = resolve_token_address(from_token, chain)
            to_addr, to_decimals = resolve_token_address(to_token, chain)
        except ValueError as e:
            print(f"Error: {e}")
            continue

        print(f"\nFetching quotes for {from_token} -> {to_token} on {chain}...")
        print(f"  From: {from_addr} ({from_decimals} decimals)")
        print(f"  To: {to_addr} ({to_decimals} decimals)")

        for slippage in slippages:
            # Convert all amounts to wei upfront
            amounts_wei = [int(Decimal(str(a)) * Decimal(10**from_decimals)) for a in amounts]

            print(f"\n  Slippage: {slippage}%")
            print(f"  Fetching quotes by provider (all sizes per provider)...")

            # Fetch quotes organized by provider - all sizes for each provider together
            quotes_by_provider = get_quotes_by_provider(
                chain, from_addr, to_addr, amounts_wei, slippage,
                from_decimals, to_decimals, rate_limiter
            )

            # Report fetch results
            for provider, quotes in quotes_by_provider.items():
                successful = sum(1 for q in quotes.values() if q.success)
                print(f"    {provider}: {successful}/{len(quotes)} successful")

            # Calculate price impact per provider
            impact_results = calculate_price_impact_per_provider(
                quotes_by_provider, amounts, amounts_wei, from_decimals, to_decimals
            )

            # Output results
            if output_json:
                print_json_output_per_provider(
                    impact_results, from_token, to_token, from_decimals, to_decimals, chain, slippage
                )
            else:
                print_summary_per_provider(
                    impact_results, from_token, to_token, from_decimals, to_decimals, chain, slippage, amounts
                )


def parse_list_arg(value: str) -> list:
    """Parse comma-separated string into list"""
    return [x.strip() for x in value.split(",") if x.strip()]


def parse_float_list(value: str) -> list:
    """Parse comma-separated string into list of floats"""
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(
        description="Estimate price impact via DEX aggregator APIs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage - WETH to USDC on Base
  python price_impact_study.py --amounts "0.1,1,10,100" --chains "base" --from-token WETH --to-token USDC

  # Multiple chains and slippages
  python price_impact_study.py --amounts "1,10,100" --chains "base,arbitrum" --from-token WETH --to-token USDC --slippage "0.3,0.5"

  # With rate limiting
  python price_impact_study.py --amounts "1,10,100,1000" --chains "base" --from-token WETH --to-token wstETH --rate-limit 1

  # Using token addresses directly
  python price_impact_study.py --amounts "1,10" --chains "base" --from-token 0x4200000000000000000000000000000000000006 --to-token 0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913

  # JSON output
  python price_impact_study.py --amounts "1,10,100" --chains "base" --from-token WETH --to-token USDC --json
        """
    )

    parser.add_argument(
        "--amounts", "-a",
        type=str,
        required=True,
        help="Comma-separated list of trade amounts in tokens (e.g., '0.1,1,10,100')"
    )

    parser.add_argument(
        "--chains", "-c",
        type=str,
        default="base",
        help="Comma-separated list of chains (e.g., 'base,arbitrum,ethereum')"
    )

    parser.add_argument(
        "--from-token", "-f",
        type=str,
        required=True,
        help="Source token symbol or address (e.g., 'WETH' or '0x...')"
    )

    parser.add_argument(
        "--to-token", "-t",
        type=str,
        required=True,
        help="Destination token symbol or address (e.g., 'USDC' or '0x...')"
    )

    parser.add_argument(
        "--slippage", "-s",
        type=str,
        default="0.5",
        help="Comma-separated list of slippage tolerances in percent (e.g., '0.3,0.5,1.0')"
    )

    parser.add_argument(
        "--rate-limit", "-r",
        type=float,
        default=2.0,
        help="Maximum requests per second (default: 2)"
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON instead of formatted table"
    )

    args = parser.parse_args()

    # Parse arguments
    amounts = parse_float_list(args.amounts)
    chains = parse_list_arg(args.chains)
    slippages = parse_float_list(args.slippage)

    print(f"Trade amounts: {amounts}")
    print(f"Chains: {chains}")
    print(f"From token: {args.from_token}")
    print(f"To token: {args.to_token}")
    print(f"Slippages: {slippages}")
    print(f"Rate limit: {args.rate_limit} req/s")

    # Run the study
    run_study(
        amounts=amounts,
        chains=chains,
        from_token=args.from_token,
        to_token=args.to_token,
        slippages=slippages,
        rate_limit=args.rate_limit,
        output_json=args.json
    )


if __name__ == "__main__":
    main()
