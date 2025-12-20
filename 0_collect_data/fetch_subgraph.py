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

        # Progress log file (tracks successful skips)
        self.progress_log = csv_filename.replace(".csv", "_progress.log")

        # Threading coordination
        self.skip = 0
        self.done_event = threading.Event()
        self.skip_lock = threading.Lock()
        self.file_lock = threading.Lock()
        self.progress_lock = threading.Lock()
        self.header_written = False
        self.completed_skips = set()  # Track completed skips in memory

        # Retry settings
        self.retry_delay = 5  # seconds (infinite retries)

        # Time threshold (one hour ago from current UTC time)
        current_time = int(datetime.datetime.now(datetime.UTC).timestamp())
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

    def worker(self, thread_id=0):
        """Worker thread that fetches batches of data."""
        consecutive_empty = 0
        tid = f"T{thread_id}"

        while not self.done_event.is_set():
            # Reserve a skip value atomically
            with self.skip_lock:
                current_skip = self.skip
                self.skip += self.batch_size

            records = None
            attempt = 0
            interrupted = False

            # Try fetching the batch with infinite retries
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

                    # Check for GraphQL errors
                    if "errors" in result:
                        print(f"[{tid} skip {current_skip}] GraphQL error: {result['errors']}, attempt {attempt}", flush=True)
                        time.sleep(self.retry_delay)
                        continue

                    records = result.get("data", {}).get(self.get_data_key(), [])
                    break  # Success

                except requests.exceptions.Timeout:
                    print(f"[{tid} skip {current_skip}] Timeout, attempt {attempt}", flush=True)
                    time.sleep(self.retry_delay)
                except Exception as e:
                    print(f"[{tid} skip {current_skip}] Error: {e}, attempt {attempt}", flush=True)
                    time.sleep(self.retry_delay)
            else:
                # Loop exited because done_event was set, not because we got data
                interrupted = True

            # If interrupted by done_event, don't process as empty
            if interrupted and records is None:
                print(f"[{tid} skip {current_skip}] Interrupted, will retry on resume", flush=True)
                continue

            # Handle truly empty response
            if records is None or not records:
                consecutive_empty += 1
                print(f"[{tid} skip {current_skip}] Empty response (consecutive: {consecutive_empty})", flush=True)

                # If we get multiple consecutive empty responses, signal end of data
                if consecutive_empty >= 3:
                    self.done_event.set()
                    print(f"[{tid} skip {current_skip}] Detected end of data", flush=True)
                continue
            else:
                consecutive_empty = 0  # Reset on successful fetch

            # Check timestamp threshold
            timestamp_field = self.get_timestamp_field()
            last_timestamp = int(records[-1][timestamp_field])
            print(f"[{tid} skip {current_skip}] Fetched {len(records)} records, last timestamp: {last_timestamp}", flush=True)

            # Check if we've reached current time
            if last_timestamp > self.threshold:
                print(f"[{tid} skip {current_skip}] Reached current time threshold", flush=True)
                self.done_event.set()

            # Write batch to CSV (with lock)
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
                    continue  # Don't log as complete if write failed

            # Write to progress log (with lock) - only after successful CSV write
            with self.progress_lock:
                try:
                    with open(self.progress_log, "a") as f:
                        f.write(f"{current_skip}\n")
                    self.completed_skips.add(current_skip)
                except Exception as e:
                    print(f"[{tid} skip {current_skip}] Error writing to progress log: {e}", flush=True)

    def resume_from_progress(self):
        """
        Check progress log for completed skips and find all gaps.
        Returns (missing_skips, next_skip) where missing_skips is a list of gaps to fill.
        """
        if not os.path.exists(self.progress_log):
            return [], 0

        try:
            with open(self.progress_log, "r") as f:
                completed = set(int(line.strip()) for line in f if line.strip())

            if not completed:
                return [], 0

            self.completed_skips = completed

            # Sort and rewrite the log file (dedup and order)
            sorted_skips = sorted(completed)
            with open(self.progress_log, "w") as f:
                for skip in sorted_skips:
                    f.write(f"{skip}\n")

            # Find all gaps
            max_skip = max(completed)
            expected_skips = set(range(0, max_skip + self.batch_size, self.batch_size))
            missing_skips = sorted(expected_skips - completed)

            print(f"Loaded {len(completed)} completed batches from progress log", flush=True)
            if missing_skips:
                print(f"Found {len(missing_skips)} gaps to fill: {missing_skips[:10]}{'...' if len(missing_skips) > 10 else ''}", flush=True)
            print(f"Will continue from skip {max_skip + self.batch_size} after filling gaps", flush=True)

            # Check if we have header in CSV
            if os.path.exists(self.csv_filename) and os.path.getsize(self.csv_filename) > 0:
                self.header_written = True

            return missing_skips, max_skip + self.batch_size

        except Exception as e:
            print(f"Error reading progress log: {e}. Starting fresh.", flush=True)
            return [], 0

    def fetch(self):
        """Main fetch method - starts threads and waits for completion."""
        missing_skips, next_skip = self.resume_from_progress()

        # Phase 1: Fill gaps if any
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
                print(f"Gap-fill thread {i} spawned", flush=True)

            for t in threads:
                t.join()

            print("Gap filling complete", flush=True)

        # Phase 2: Continue fetching new data
        print(f"\n=== Phase 2: Fetching new data from skip {next_skip} ===", flush=True)
        self.skip = next_skip
        self.done_event.clear()

        threads = []
        for i in range(self.num_threads):
            t = threading.Thread(target=self.worker, args=(i,))
            threads.append(t)
            t.start()
            print(f"Thread {i} spawned", flush=True)

        for t in threads:
            t.join()

        print("All threads joined", flush=True)

        # Sort and deduplicate the results
        self.sort_and_dedupe()

    def worker_fill_gaps(self, thread_id=0):
        """Worker thread that fills gaps from pending_skips list."""
        tid = f"G{thread_id}"  # G for gap-fill thread

        while not self.done_event.is_set():
            # Get next skip from pending list
            with self.pending_skips_lock:
                if not self.pending_skips:
                    break
                current_skip = self.pending_skips.pop(0)

            # Skip if already completed (race condition check)
            if current_skip in self.completed_skips:
                continue

            records = None
            attempt = 0

            # Try fetching the batch with infinite retries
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

            # Handle empty response (gap may be at end of data)
            if records is None or not records:
                print(f"[{tid} skip {current_skip}] Empty response, marking as complete", flush=True)
                with self.progress_lock:
                    with open(self.progress_log, "a") as f:
                        f.write(f"{current_skip}\n")
                    self.completed_skips.add(current_skip)
                continue

            timestamp_field = self.get_timestamp_field()
            last_timestamp = int(records[-1][timestamp_field])
            print(f"[{tid} skip {current_skip}] Fetched {len(records)} records, last timestamp: {last_timestamp}", flush=True)

            # Write batch to CSV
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

            # Write to progress log
            with self.progress_lock:
                try:
                    with open(self.progress_log, "a") as f:
                        f.write(f"{current_skip}\n")
                    self.completed_skips.add(current_skip)
                except Exception as e:
                    print(f"[{tid} skip {current_skip}] Error writing to progress log: {e}", flush=True)

    def sort_and_dedupe(self):
        """Sort the CSV file by timestamp, deduplicate by id, and save."""
        try:
            df = pd.read_csv(self.csv_filename)
            original_count = len(df)

            # Deduplicate by id
            df = df.drop_duplicates(subset=["id"], keep="first")
            deduped_count = len(df)

            # Sort by timestamp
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
    "uniswap_arbitrum": "https://gateway.thegraph.com/api/" + os.environ["THE_GRAPH_API_KEY"] + "/subgraphs/id/FbCGRftH4a3yZugY7TnbYgPJVEv2LvMT6oF1fxPe9aJM",
}

POOL_PRESETS = {
    "wsteth_eth_mainnet": "0x109830a1aaad605bbf02a9dfa7b0b92ec2fb7daa",
    "wsteth_eth_base": "0x20E068D76f9E90b90604500B84c7e19dCB923e7e",
    "wsteth_eth_arbitrum": "0x35218a1cbac5bbc3e57fd9bd38219d37571b3537",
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
  python fetch_subgraph.py --type uniswap --network uniswap_base --pool wsteth_eth_base --output swaps.csv

  # Fetch Lido transfers
  python fetch_subgraph.py --type lido --subgraph_url <URL> --output lido_transfers.csv

  # Fetch with custom pool address
  python fetch_subgraph.py --type uniswap --network uniswap_mainnet --pool 0x123... --output swaps.csv

  # Start fresh (ignore progress log)
  python fetch_subgraph.py --type uniswap --network uniswap_mainnet --pool wsteth_eth_mainnet --output swaps.csv --fresh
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
    parser.add_argument("--fresh", action="store_true", help="Start fresh, ignore progress log")
    args = parser.parse_args()

    # Resolve subgraph URL
    subgraph_url = args.subgraph_url or SUBGRAPH_URLS.get(args.network)
    if not subgraph_url:
        parser.error("Either --network or --subgraph_url is required")

    # Handle fresh start
    if args.fresh:
        progress_log = args.output.replace(".csv", "_progress.log")
        if os.path.exists(progress_log):
            os.remove(progress_log)
            print(f"Removed progress log: {progress_log}", flush=True)
        if os.path.exists(args.output):
            os.remove(args.output)
            print(f"Removed output file: {args.output}", flush=True)

    if args.type == "uniswap":
        if not args.pool:
            parser.error("--pool is required for uniswap type")
        # Resolve pool address from preset if needed
        pool_address = POOL_PRESETS.get(args.pool, args.pool)
        fetch_uniswap_swaps(subgraph_url, pool_address, args.output, args.threads)
    elif args.type == "lido":
        fetch_lido_transfers(subgraph_url, args.output, args.threads)
