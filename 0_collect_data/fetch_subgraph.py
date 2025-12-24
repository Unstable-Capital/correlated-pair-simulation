#!/usr/bin/env python3
"""
Modular multi-threaded GraphQL subgraph fetcher.
Supports multiple protocols (Uniswap, Aerodrome, Camelot, etc.) across multiple chains.

Usage:
  # Fetch swaps using protocol/chain/pair
  python fetch_subgraph.py --protocol uniswap --chain base --pair wsteth/weth --output swaps.csv

  # Fetch swaps using direct pool address
  python fetch_subgraph.py --protocol aerodrome --chain base --pool 0x861a... --output swaps.csv

  # Fetch Lido exchange rate data
  python fetch_subgraph.py --protocol lido --chain mainnet --output lido.csv
"""
import os
import requests
import threading
import time
import datetime
import pandas as pd
from abc import ABC, abstractmethod
from urllib.request import urlopen, Request
from urllib.error import URLError
import json

# ============================================================================
# CONFIGURATION - Add new protocols/chains/pools here
# ============================================================================

API_KEY = os.environ['THE_GRAPH_API_KEY']

# Subgraph URLs organized by protocol and chain
SUBGRAPH_CONFIG = {
    "uniswap": {
        "base": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/HMuAwufqZ1YCRmzL2SfHTVkzZovC9VL2UAKhjvRqKiR1",
        "arbitrum": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/FbCGRftH4a3yZugY7TnbYgPJVEv2LvMT6oF1fxPe9aJM",
        "mainnet": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/5zvR82QoaXYFyDEKLZ9t6v9adgnptxYpKpSbxtgVENFV",
    },
    "aerodrome": {
        "base": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/GENunSHWLBXm59mBSgPzQ8metBEp9YDfdqwFr91Av1UM",
    },
    # Camelot uses Algebra-based concentrated liquidity - no public subgraph on The Graph
    # Their V3 subgraph (8zagL...) uses V2-style schema, not compatible
    "lido": {
        "mainnet": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/Sxx812XgeKyzQPaBpR5YZWmGV5fZuBaPdh7DFhzSwiQ",
    },
    # Balancer V3 Vault subgraph - contains pools and swaps
    "balancer_v3": {
        "mainnet": f"https://gateway.thegraph.com/api/{API_KEY}/subgraphs/id/4rixbLvpuBCwXTJSwyAzQgsLR8KprnyMfyCuXT8Fj5cd",
    },
}

# Token addresses by chain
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
    "eth": {
        "base": "0x4200000000000000000000000000000000000006",  # WETH on L2s
        "arbitrum": "0x82af49447d8a07e3bd95bd0d56f35241523fbab1",
        "mainnet": "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",
    },
}

# Known pool addresses by protocol/chain/pair
# Format: "protocol:chain:token0/token1" -> pool_address
POOL_REGISTRY = {
    # Uniswap V3
    "uniswap:mainnet:wsteth/weth": "0x109830a1aaad605bbf02a9dfa7b0b92ec2fb7daa",
    "uniswap:base:wsteth/weth": "0x20E068D76f9E90b90604500B84c7e19dCB923e7e",
    "uniswap:arbitrum:wsteth/weth": "0x35218a1cbac5bbc3e57fd9bd38219d37571b3537",
    # Aerodrome (Base)
    "aerodrome:base:wsteth/weth": "0x861a2922be165a5bd41b1e482b49216b465e1b5f",
    "aerodrome:base:weth/wsteth": "0x861a2922be165a5bd41b1e482b49216b465e1b5f",  # Same pool, reverse order
    # Balancer V3 (mainnet) - uses wrapped Aave tokens (waEthLidowstETH/waEthLidoWETH)
    "balancer_v3:mainnet:wsteth/weth": "0xc4ce391d82d164c166df9c8336ddf84206b2f812",
    "balancer_v3:mainnet:weth/wsteth": "0xc4ce391d82d164c166df9c8336ddf84206b2f812",  # Same pool
}


# ============================================================================
# POOL DISCOVERY - Auto-find pools from subgraph
# ============================================================================

def discover_pool(protocol: str, chain: str, token0: str, token1: str) -> str:
    """
    Discover pool address from subgraph by querying for token pair.
    Returns the highest TVL pool for the pair.
    """
    # First check registry
    key1 = f"{protocol}:{chain}:{token0}/{token1}"
    key2 = f"{protocol}:{chain}:{token1}/{token0}"
    if key1 in POOL_REGISTRY:
        return POOL_REGISTRY[key1]
    if key2 in POOL_REGISTRY:
        return POOL_REGISTRY[key2]

    # Resolve token addresses
    t0_addr = TOKEN_ADDRESSES.get(token0.lower(), {}).get(chain, token0)
    t1_addr = TOKEN_ADDRESSES.get(token1.lower(), {}).get(chain, token1)

    # Query subgraph for pools
    subgraph_url = SUBGRAPH_CONFIG.get(protocol, {}).get(chain)
    if not subgraph_url:
        raise ValueError(f"No subgraph configured for {protocol} on {chain}")

    query = """
    query($token: String!) {
      pools(first: 20, orderBy: totalValueLockedUSD, orderDirection: desc,
            where: {or: [{token0: $token}, {token1: $token}]}) {
        id
        token0 { id symbol }
        token1 { id symbol }
        totalValueLockedUSD
      }
    }
    """

    response = requests.post(
        subgraph_url,
        json={"query": query, "variables": {"token": t0_addr.lower()}},
        timeout=30
    )
    data = response.json()

    if "errors" in data:
        raise Exception(f"GraphQL error: {data['errors']}")

    pools = data.get("data", {}).get("pools", [])

    # Find pool containing both tokens
    for pool in pools:
        pool_t0 = pool["token0"]["id"].lower()
        pool_t1 = pool["token1"]["id"].lower()
        if (pool_t0 == t0_addr.lower() and pool_t1 == t1_addr.lower()) or \
           (pool_t0 == t1_addr.lower() and pool_t1 == t0_addr.lower()):
            pool_addr = pool["id"]
            tvl = float(pool.get("totalValueLockedUSD", 0))
            print(f"Found pool {pool_addr} with ${tvl:,.0f} TVL")
            return pool_addr

    raise ValueError(f"No pool found for {token0}/{token1} on {protocol}/{chain}")


# ============================================================================
# BASE FETCHER CLASS
# ============================================================================

class SubgraphFetcher(ABC):
    """
    Abstract base class for multi-threaded subgraph data fetching.
    Subclasses must implement get_query(), get_data_key(), and get_timestamp_field().
    """

    def __init__(self, subgraph_url, csv_filename, num_threads=8, batch_size=1000):
        self.subgraph_url = subgraph_url
        self.csv_filename = csv_filename
        self.num_threads = num_threads
        self.batch_size = batch_size

        # Progress log file (tracks successful skips)
        self.progress_log = csv_filename.replace(".csv", "_progress.log")

        # Threading coordination
        self.skip = 0
        self.done_event = threading.Event()
        self.skip_lock = threading.Lock()
        self.file_lock = threading.Lock()
        self.progress_lock = threading.Lock()
        self.header_written = False
        self.completed_skips = set()

        # Retry settings
        self.retry_delay = 5

        # Time threshold (one hour ago)
        current_time = int(datetime.datetime.now(datetime.UTC).timestamp())
        self.threshold = current_time - 3600

    @abstractmethod
    def get_query(self):
        """Return the GraphQL query string."""
        pass

    @abstractmethod
    def get_data_key(self):
        """Return the key in the response data."""
        pass

    @abstractmethod
    def get_timestamp_field(self):
        """Return the timestamp field name."""
        pass

    def get_query_variables(self, current_skip):
        """Return the GraphQL query variables."""
        return {"first": self.batch_size, "skip": current_skip}

    def worker(self, thread_id=0):
        """Worker thread that fetches batches of data."""
        consecutive_empty = 0
        tid = f"T{thread_id}"

        while not self.done_event.is_set():
            with self.skip_lock:
                current_skip = self.skip
                self.skip += self.batch_size

            records = None
            attempt = 0
            interrupted = False

            while not self.done_event.is_set():
                attempt += 1
                variables = self.get_query_variables(current_skip)
                payload = {"query": self.get_query(), "variables": variables}
                try:
                    response = requests.post(self.subgraph_url, json=payload, timeout=30)
                    if response.status_code != 200:
                        print(f"[{tid} skip {current_skip}] HTTP error {response.status_code}, attempt {attempt}", flush=True)
                        time.sleep(self.retry_delay)
                        continue

                    result = response.json()

                    if "errors" in result:
                        print(f"[{tid} skip {current_skip}] GraphQL error: {result['errors']}, attempt {attempt}", flush=True)
                        time.sleep(self.retry_delay)
                        continue

                    records = result.get("data", {}).get(self.get_data_key(), [])
                    break

                except requests.exceptions.Timeout:
                    print(f"[{tid} skip {current_skip}] Timeout, attempt {attempt}", flush=True)
                    time.sleep(self.retry_delay)
                except Exception as e:
                    print(f"[{tid} skip {current_skip}] Error: {e}, attempt {attempt}", flush=True)
                    time.sleep(self.retry_delay)
            else:
                interrupted = True

            if interrupted and records is None:
                print(f"[{tid} skip {current_skip}] Interrupted, will retry on resume", flush=True)
                continue

            if records is None or not records:
                consecutive_empty += 1
                print(f"[{tid} skip {current_skip}] Empty response (consecutive: {consecutive_empty})", flush=True)

                if consecutive_empty >= 3:
                    self.done_event.set()
                    print(f"[{tid} skip {current_skip}] Detected end of data", flush=True)
                continue
            else:
                consecutive_empty = 0

            timestamp_field = self.get_timestamp_field()
            last_timestamp = int(records[-1][timestamp_field])
            print(f"[{tid} skip {current_skip}] Fetched {len(records)} records, last timestamp: {last_timestamp}", flush=True)

            if last_timestamp > self.threshold:
                print(f"[{tid} skip {current_skip}] Reached current time threshold", flush=True)
                self.done_event.set()

            with self.file_lock:
                try:
                    with open(self.csv_filename, "a", newline="", encoding="utf-8") as f:
                        df = pd.DataFrame(records)
                        if not self.header_written:
                            df.to_csv(f, index=False, header=True)
                            self.header_written = True
                        else:
                            df.to_csv(f, index=False, header=False)
                except Exception as e:
                    print(f"[{tid} skip {current_skip}] Error writing to CSV: {e}", flush=True)
                    continue

            with self.progress_lock:
                try:
                    with open(self.progress_log, "a") as f:
                        f.write(f"{current_skip}\n")
                    self.completed_skips.add(current_skip)
                except Exception as e:
                    print(f"[{tid} skip {current_skip}] Error writing to progress log: {e}", flush=True)

    def resume_from_progress(self):
        """Check progress log for completed skips and find gaps."""
        if not os.path.exists(self.progress_log):
            return [], 0

        try:
            with open(self.progress_log, "r") as f:
                completed = set(int(line.strip()) for line in f if line.strip())

            if not completed:
                return [], 0

            self.completed_skips = completed

            sorted_skips = sorted(completed)
            with open(self.progress_log, "w") as f:
                for skip in sorted_skips:
                    f.write(f"{skip}\n")

            max_skip = max(completed)
            expected_skips = set(range(0, max_skip + self.batch_size, self.batch_size))
            missing_skips = sorted(expected_skips - completed)

            print(f"Loaded {len(completed)} completed batches from progress log", flush=True)
            if missing_skips:
                print(f"Found {len(missing_skips)} gaps to fill", flush=True)
            print(f"Will continue from skip {max_skip + self.batch_size} after filling gaps", flush=True)

            if os.path.exists(self.csv_filename) and os.path.getsize(self.csv_filename) > 0:
                self.header_written = True

            return missing_skips, max_skip + self.batch_size

        except Exception as e:
            print(f"Error reading progress log: {e}. Starting fresh.", flush=True)
            return [], 0

    def fetch(self):
        """Main fetch method."""
        missing_skips, next_skip = self.resume_from_progress()

        if missing_skips:
            print(f"\n=== Phase 1: Filling {len(missing_skips)} gaps ===", flush=True)
            self.pending_skips = missing_skips.copy()
            self.pending_skips_lock = threading.Lock()
            self.done_event.clear()

            threads = []
            for i in range(min(self.num_threads, len(missing_skips))):
                t = threading.Thread(target=self.worker_fill_gaps, args=(i,))
                threads.append(t)
                t.start()

            for t in threads:
                t.join()

            print("Gap filling complete", flush=True)

        print(f"\n=== Phase 2: Fetching new data from skip {next_skip} ===", flush=True)
        self.skip = next_skip
        self.done_event.clear()

        threads = []
        for i in range(self.num_threads):
            t = threading.Thread(target=self.worker, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        print("All threads joined", flush=True)
        self.sort_and_dedupe()

    def worker_fill_gaps(self, thread_id=0):
        """Worker thread that fills gaps."""
        tid = f"G{thread_id}"

        while not self.done_event.is_set():
            with self.pending_skips_lock:
                if not self.pending_skips:
                    break
                current_skip = self.pending_skips.pop(0)

            if current_skip in self.completed_skips:
                continue

            records = None
            attempt = 0

            while not self.done_event.is_set():
                attempt += 1
                variables = self.get_query_variables(current_skip)
                payload = {"query": self.get_query(), "variables": variables}
                try:
                    response = requests.post(self.subgraph_url, json=payload, timeout=30)
                    if response.status_code != 200:
                        time.sleep(self.retry_delay)
                        continue

                    result = response.json()

                    if "errors" in result:
                        time.sleep(self.retry_delay)
                        continue

                    records = result.get("data", {}).get(self.get_data_key(), [])
                    break

                except:
                    time.sleep(self.retry_delay)

            if records is None or not records:
                with self.progress_lock:
                    with open(self.progress_log, "a") as f:
                        f.write(f"{current_skip}\n")
                    self.completed_skips.add(current_skip)
                continue

            timestamp_field = self.get_timestamp_field()
            last_timestamp = int(records[-1][timestamp_field])
            print(f"[{tid} skip {current_skip}] Fetched {len(records)} records", flush=True)

            with self.file_lock:
                try:
                    with open(self.csv_filename, "a", newline="", encoding="utf-8") as f:
                        df = pd.DataFrame(records)
                        if not self.header_written:
                            df.to_csv(f, index=False, header=True)
                            self.header_written = True
                        else:
                            df.to_csv(f, index=False, header=False)
                except Exception as e:
                    continue

            with self.progress_lock:
                with open(self.progress_log, "a") as f:
                    f.write(f"{current_skip}\n")
                self.completed_skips.add(current_skip)

    def sort_and_dedupe(self):
        """Sort and deduplicate the CSV file."""
        try:
            df = pd.read_csv(self.csv_filename)
            original_count = len(df)

            df = df.drop_duplicates(subset=["id"], keep="first")
            deduped_count = len(df)

            timestamp_field = self.get_timestamp_field()
            df[timestamp_field] = pd.to_numeric(df[timestamp_field], errors="coerce")
            df.sort_values(timestamp_field, inplace=True)

            sorted_csv_filename = self.csv_filename.replace(".csv", "_sorted.csv")
            df.to_csv(sorted_csv_filename, index=False)

            if original_count != deduped_count:
                print(f"Deduped {original_count - deduped_count} duplicate records", flush=True)
            print(f"Sorted data saved to {sorted_csv_filename} ({deduped_count} records)", flush=True)

        except Exception as e:
            print(f"Error sorting/deduping CSV: {e}", flush=True)


# ============================================================================
# PROTOCOL-SPECIFIC FETCHERS
# ============================================================================

class SwapFetcher(SubgraphFetcher):
    """
    Generic swap fetcher that works with Uniswap V3, Aerodrome, Camelot, etc.
    These protocols share similar subgraph schemas.
    """

    QUERY = """
query swaps($first: Int!, $skip: Int!, $pool: String!) {
  swaps(
    first: $first,
    skip: $skip,
    orderBy: timestamp,
    orderDirection: asc,
    where: { pool: $pool }
  ) {
    id
    sender
    recipient
    origin
    amount0
    amount1
    amountUSD
    timestamp
    sqrtPriceX96
    tick
    logIndex
    token0 { id symbol }
    token1 { id symbol }
    transaction { id blockNumber gasUsed gasPrice }
  }
}
"""

    def __init__(self, subgraph_url, csv_filename, pool_address, num_threads=8, batch_size=1000):
        super().__init__(subgraph_url, csv_filename, num_threads, batch_size)
        self.pool_address = pool_address.lower()

    def get_query(self):
        return self.QUERY

    def get_data_key(self):
        return "swaps"

    def get_timestamp_field(self):
        return "timestamp"

    def get_query_variables(self, current_skip):
        return {"first": self.batch_size, "skip": current_skip, "pool": self.pool_address}


class LidoTransferFetcher(SubgraphFetcher):
    """Fetcher for Lido transfer data (tracks wstETH exchange rate)."""

    QUERY = """
query lidoTransfers($first: Int!, $skip: Int!) {
  lidoTransfers(
    first: $first,
    orderBy: blockTime,
    orderDirection: asc,
    skip: $skip
  ) {
    id
    from
    to
    value
    balanceAfterDecrease
    balanceAfterIncrease
    block
    blockTime
    logIndex
    shares
    sharesAfterDecrease
    sharesAfterIncrease
    sharesBeforeDecrease
    sharesBeforeIncrease
    totalPooledEther
    totalShares
    transactionHash
    transactionIndex
  }
}
"""

    def __init__(self, subgraph_url, csv_filename, num_threads=8, batch_size=1000):
        super().__init__(subgraph_url, csv_filename, num_threads, batch_size)

    def get_query(self):
        return self.QUERY

    def get_data_key(self):
        return "lidoTransfers"

    def get_timestamp_field(self):
        return "blockTime"


class BalancerV3SwapFetcher(SubgraphFetcher):
    """
    Fetcher for Balancer V3 swap data.

    Note: Balancer V3 does NOT provide sqrtPriceX96 like Uniswap.
    The price must be calculated from tokenAmountOut/tokenAmountIn.
    This is an execution price (includes slippage), not a mid price.

    For wstETH/WETH pool, the tokens are wrapped Aave tokens:
    - waEthLidowstETH (Wrapped Aave Ethereum Lido wstETH)
    - waEthLidoWETH (Wrapped Aave Ethereum Lido WETH)
    """

    QUERY = """
query balancerSwaps($first: Int!, $skip: Int!, $pool: Bytes!) {
  swaps(
    first: $first,
    skip: $skip,
    orderBy: blockTimestamp,
    orderDirection: asc,
    where: { pool: $pool }
  ) {
    id
    pool
    tokenIn
    tokenOut
    tokenInSymbol
    tokenOutSymbol
    tokenAmountIn
    tokenAmountOut
    swapFeePercentage
    blockNumber
    blockTimestamp
    transactionHash
  }
}
"""

    def __init__(self, subgraph_url, csv_filename, pool_address, num_threads=8, batch_size=1000):
        super().__init__(subgraph_url, csv_filename, num_threads, batch_size)
        self.pool_address = pool_address.lower()

    def get_query(self):
        return self.QUERY

    def get_data_key(self):
        return "swaps"

    def get_timestamp_field(self):
        return "blockTimestamp"

    def get_query_variables(self, current_skip):
        return {"first": self.batch_size, "skip": current_skip, "pool": self.pool_address}


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def fetch_swaps(protocol: str, chain: str, pair: str = None, pool: str = None,
                output: str = "swaps.csv", threads: int = 8):
    """
    Fetch swap data for a protocol/chain/pair combination.

    Args:
        protocol: Protocol name (uniswap, aerodrome, balancer_v3)
        chain: Chain name (base, arbitrum, mainnet)
        pair: Token pair like "wsteth/weth" (optional if pool provided)
        pool: Pool address (optional if pair provided)
        output: Output CSV file path
        threads: Number of fetch threads
    """
    # Get subgraph URL
    subgraph_url = SUBGRAPH_CONFIG.get(protocol, {}).get(chain)
    if not subgraph_url:
        raise ValueError(f"No subgraph for {protocol} on {chain}")

    # Resolve pool address
    if pool:
        pool_address = pool
    elif pair:
        tokens = pair.lower().split("/")
        if len(tokens) != 2:
            raise ValueError(f"Invalid pair format: {pair}. Use token0/token1")
        # For balancer_v3, use registry directly (different discovery logic)
        if protocol == "balancer_v3":
            key1 = f"{protocol}:{chain}:{tokens[0]}/{tokens[1]}"
            key2 = f"{protocol}:{chain}:{tokens[1]}/{tokens[0]}"
            pool_address = POOL_REGISTRY.get(key1) or POOL_REGISTRY.get(key2)
            if not pool_address:
                raise ValueError(f"No registered pool for {pair} on {protocol}/{chain}")
        else:
            pool_address = discover_pool(protocol, chain, tokens[0], tokens[1])
    else:
        raise ValueError("Either --pair or --pool is required")

    print(f"Fetching {protocol} swaps on {chain}")
    print(f"Pool: {pool_address}")
    print(f"Output: {output}")

    # Use appropriate fetcher based on protocol
    if protocol == "balancer_v3":
        fetcher = BalancerV3SwapFetcher(subgraph_url, output, pool_address, threads)
    else:
        fetcher = SwapFetcher(subgraph_url, output, pool_address, threads)
    fetcher.fetch()


def fetch_lido(output: str = "lido.csv", threads: int = 8):
    """Fetch Lido transfer data."""
    subgraph_url = SUBGRAPH_CONFIG["lido"]["mainnet"]
    fetcher = LidoTransferFetcher(subgraph_url, output, threads)
    fetcher.fetch()


def list_protocols():
    """List all available protocols and chains."""
    print("\nAvailable protocols and chains:\n")
    for protocol, chains in SUBGRAPH_CONFIG.items():
        print(f"  {protocol}:")
        for chain in chains:
            print(f"    - {chain}")
    print("\nKnown token pairs:")
    for key in POOL_REGISTRY:
        print(f"    {key}")


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Fetch blockchain data from subgraphs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List available protocols
  python fetch_subgraph.py --list

  # Fetch Uniswap swaps for wstETH/WETH on Base
  python fetch_subgraph.py --protocol uniswap --chain base --pair wsteth/weth --output swaps.csv

  # Fetch Aerodrome swaps (auto-discovers highest TVL pool)
  python fetch_subgraph.py --protocol aerodrome --chain base --pair wsteth/weth --output aero_swaps.csv

  # Fetch using known pool address
  python fetch_subgraph.py --protocol aerodrome --chain base --pool 0x861a2922... --output swaps.csv

  # Fetch Lido exchange rate data
  python fetch_subgraph.py --protocol lido --chain mainnet --output lido.csv

  # Resume interrupted fetch (automatic)
  python fetch_subgraph.py --protocol uniswap --chain base --pair wsteth/weth --output swaps.csv

  # Start fresh (ignore progress)
  python fetch_subgraph.py --protocol uniswap --chain base --pair wsteth/weth --output swaps.csv --fresh
        """
    )
    parser.add_argument("--list", action="store_true", help="List available protocols and chains")
    parser.add_argument("--protocol", type=str, help="Protocol (uniswap, aerodrome, camelot, lido)")
    parser.add_argument("--chain", type=str, help="Chain (base, arbitrum, mainnet)")
    parser.add_argument("--pair", type=str, help="Token pair (e.g., wsteth/weth)")
    parser.add_argument("--pool", type=str, help="Pool address (alternative to --pair)")
    parser.add_argument("--output", type=str, help="Output CSV file path")
    parser.add_argument("--threads", type=int, default=8, help="Number of threads (default: 8)")
    parser.add_argument("--fresh", action="store_true", help="Start fresh, ignore progress log")

    args = parser.parse_args()

    if args.list:
        list_protocols()
        exit(0)

    if not args.protocol:
        parser.error("--protocol is required (or use --list)")

    if not args.output:
        parser.error("--output is required")

    # Handle fresh start
    if args.fresh:
        progress_log = args.output.replace(".csv", "_progress.log")
        for f in [progress_log, args.output]:
            if os.path.exists(f):
                os.remove(f)
                print(f"Removed: {f}")

    # Route to appropriate fetcher
    if args.protocol == "lido":
        fetch_lido(args.output, args.threads)
    else:
        if not args.chain:
            parser.error("--chain is required for swap data")
        if not args.pair and not args.pool:
            parser.error("Either --pair or --pool is required")

        fetch_swaps(
            protocol=args.protocol,
            chain=args.chain,
            pair=args.pair,
            pool=args.pool,
            output=args.output,
            threads=args.threads
        )
