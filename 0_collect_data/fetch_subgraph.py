#!/usr/bin/env python3
"""
Generic multi-threaded GraphQL subgraph fetcher.
Base class that handles threading, retries, resume logic, and CSV writing.
"""
import os
import requests
import threading
import time
import datetime
import pandas as pd
from abc import ABC, abstractmethod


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

        # Threading coordination
        self.skip = 0
        self.done_event = threading.Event()
        self.skip_lock = threading.Lock()
        self.file_lock = threading.Lock()
        self.header_written = False

        # Time threshold (one hour ago from current UTC time)
        current_time = int(datetime.datetime.utcnow().timestamp())
        self.threshold = current_time - 3600

    @abstractmethod
    def get_query(self):
        """Return the GraphQL query string."""
        pass

    @abstractmethod
    def get_data_key(self):
        """Return the key in the response data (e.g., 'swaps', 'lidoTransfers')."""
        pass

    @abstractmethod
    def get_timestamp_field(self):
        """Return the timestamp field name in the data (e.g., 'timestamp', 'blockTime')."""
        pass

    def get_query_variables(self, current_skip):
        """
        Return the GraphQL query variables. Override if additional variables are needed.
        """
        return {"first": self.batch_size, "skip": current_skip}

    def worker(self):
        """Worker thread that fetches batches of data."""
        while not self.done_event.is_set():
            # Reserve a skip value atomically
            with self.skip_lock:
                current_skip = self.skip
                self.skip += self.batch_size

            success = False
            records = None

            # Try fetching the batch using the reserved skip
            while not success and not self.done_event.is_set():
                variables = self.get_query_variables(current_skip)
                payload = {"query": self.get_query(), "variables": variables}
                try:
                    response = requests.post(self.subgraph_url, json=payload)
                    if response.status_code != 200:
                        print(f"Error at skip {current_skip}: {response.text}")
                        raise Exception("Fetch error")
                    result = response.json()
                    records = result.get("data", {}).get(self.get_data_key(), [])
                    success = True
                except Exception as e:
                    print(f"Thread error at skip {current_skip}, retrying after 5 seconds: {e}")
                    time.sleep(5)

            # If no data is returned, signal completion
            if records is None or not records:
                self.done_event.set()
                break

            # Check timestamp threshold
            timestamp_field = self.get_timestamp_field()
            last_timestamp = int(records[-1][timestamp_field])
            print(f"Batch last timestamp (skip {current_skip}): {last_timestamp}")

            if last_timestamp > self.threshold:
                self.done_event.set()

            # Write batch to CSV
            with self.file_lock:
                with open(self.csv_filename, "a", newline="", encoding="utf-8") as f:
                    df = pd.DataFrame(records)
                    if not self.header_written:
                        df.to_csv(f, index=False, header=True)
                        self.header_written = True
                    else:
                        df.to_csv(f, index=False, header=False)

    def resume_from_existing(self):
        """Check for existing file and set skip value for resume."""
        if os.path.exists(self.csv_filename) and os.path.getsize(self.csv_filename) > 0:
            try:
                df_existing = pd.read_csv(self.csv_filename)
                timestamp_field = self.get_timestamp_field()
                df_existing[timestamp_field] = pd.to_numeric(df_existing[timestamp_field], errors="coerce")
                df_existing.sort_values(timestamp_field, inplace=True)
                last_timestamp = df_existing[timestamp_field].iloc[-1]
                print(f"Resuming from last {timestamp_field}: {last_timestamp}")
                self.skip = len(df_existing)
                self.header_written = True
            except Exception as e:
                print(f"Error reading existing file: {e}. Starting fresh.")
                self.skip = 0
                self.header_written = False
        else:
            # Ensure the file exists
            with open(self.csv_filename, "a", newline="", encoding="utf-8") as f:
                pass
            self.skip = 0
            self.header_written = False

    def fetch(self):
        """Main fetch method - starts threads and waits for completion."""
        self.resume_from_existing()

        # Start worker threads
        threads = []
        for i in range(self.num_threads):
            t = threading.Thread(target=self.worker)
            threads.append(t)
            t.start()
            print(f"Thread {i} spawned")

        for t in threads:
            t.join()
            print("Thread joined")

        # Sort the results
        self.sort_results()

    def sort_results(self):
        """Sort the CSV file by timestamp and save to a new file."""
        try:
            df = pd.read_csv(self.csv_filename)
            timestamp_field = self.get_timestamp_field()
            df[timestamp_field] = pd.to_numeric(df[timestamp_field], errors="coerce")
            df.sort_values(timestamp_field, inplace=True)
            sorted_csv_filename = self.csv_filename.replace(".csv", "_sorted.csv")
            df.to_csv(sorted_csv_filename, index=False)
            print(f"Sorted data saved to {sorted_csv_filename}")
        except Exception as e:
            print(f"Error sorting CSV: {e}")


class UniswapSwapFetcher(SubgraphFetcher):
    """Fetcher for Uniswap V3 swap data."""

    QUERY = """
query swaps($first: Int!, $skip: Int!, $pool: String!) {
  swaps(
    first: $first,
    skip: $skip,
    orderBy: timestamp,
    orderDirection: asc,
    where: { pool: $pool }
  ) {
    sender
    recipient
    amount0
    amount1
    timestamp
    amountUSD
    id
    logIndex
    origin
    sqrtPriceX96
    tick
    token0 {
      id
      symbol
    }
    token1 {
      id
      symbol
    }
    transaction {
      id
      blockNumber
      gasUsed
      gasPrice
    }
  }
}
"""

    def __init__(self, subgraph_url, csv_filename, pool_address, num_threads=32, batch_size=1000):
        super().__init__(subgraph_url, csv_filename, num_threads, batch_size)
        self.pool_address = pool_address

    def get_query(self):
        return self.QUERY

    def get_data_key(self):
        return "swaps"

    def get_timestamp_field(self):
        return "timestamp"

    def get_query_variables(self, current_skip):
        return {"first": self.batch_size, "skip": current_skip, "pool": self.pool_address}


class LidoTransferFetcher(SubgraphFetcher):
    """Fetcher for Lido transfer data."""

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


# Network presets
SUBGRAPH_URLS = {
    "uniswap_mainnet": "https://gateway.thegraph.com/api/" + os.environ["THE_GRAPH_API_KEY"] + "/subgraphs/id/5zvR82QoaXYFyDEKLZ9t6v9adgnptxYpKpSbxtgVENFV",
    "uniswap_base": "https://gateway.thegraph.com/api/" + os.environ["THE_GRAPH_API_KEY"] + "/subgraphs/id/HMuAwufqZ1YCRmzL2SfHTVkzZovC9VL2UAKhjvRqKiR1",
}

POOL_PRESETS = {
    "wsteth_eth_mainnet": "0x109830a1aaad605bbf02a9dfa7b0b92ec2fb7daa",
    "wsteth_eth_base": "0x20E068D76f9E90b90604500B84c7e19dCB923e7e",
}


# Convenience functions for programmatic usage
def fetch_uniswap_swaps(subgraph_url, pool_address, output_file, num_threads=32):
    """Fetch Uniswap swap data."""
    fetcher = UniswapSwapFetcher(subgraph_url, output_file, pool_address, num_threads)
    fetcher.fetch()


def fetch_lido_transfers(subgraph_url, output_file, num_threads=8):
    """Fetch Lido transfer data."""
    fetcher = LidoTransferFetcher(subgraph_url, output_file, num_threads)
    fetcher.fetch()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Fetch blockchain data from subgraphs (Uniswap swaps or Lido transfers)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Fetch Uniswap swaps for wstETH/ETH on Base
  python fetch_data.py --type uniswap --network uniswap_base --pool wsteth_eth_base --output swaps.csv

  # Fetch Lido transfers
  python fetch_data.py --type lido --subgraph_url <URL> --output lido_transfers.csv

  # Fetch with custom pool address
  python fetch_data.py --type uniswap --network uniswap_mainnet --pool 0x123... --output swaps.csv
        """
    )
    parser.add_argument("--type", type=str, choices=["uniswap", "lido"], required=True,
                        help="Type of data to fetch")
    parser.add_argument("--network", type=str, choices=list(SUBGRAPH_URLS.keys()),
                        help="Network preset (alternative to --subgraph_url)")
    parser.add_argument("--subgraph_url", type=str, help="Subgraph URL (or use --network)")
    parser.add_argument("--pool", type=str,
                        help="Pool address or preset name (e.g., wsteth_eth_base)")
    parser.add_argument("--output", type=str, required=True, help="Output CSV file path")
    parser.add_argument("--threads", type=int, default=8, help="Number of threads (default: 8)")
    args = parser.parse_args()

    # Resolve subgraph URL
    subgraph_url = args.subgraph_url or SUBGRAPH_URLS.get(args.network)
    if not subgraph_url:
        parser.error("Either --network or --subgraph_url is required")

    if args.type == "uniswap":
        if not args.pool:
            parser.error("--pool is required for uniswap type")
        # Resolve pool address from preset if needed
        pool_address = POOL_PRESETS.get(args.pool, args.pool)
        fetch_uniswap_swaps(subgraph_url, pool_address, args.output, args.threads)
    elif args.type == "lido":
        fetch_lido_transfers(subgraph_url, args.output, args.threads)
