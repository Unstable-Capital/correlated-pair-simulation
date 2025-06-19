import os
import requests
import threading
import time
import datetime
import pandas as pd
import argparse

# GraphQL query for Uniswap swaps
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

# Global variables for coordinating threads
skip = 0            # Next batch offset
first = 1000        # Batch size for each request
done_event = None   # Thread-safe event for signaling completion
skip_lock = None    # Mutex to protect access to 'skip'
file_lock = None    # Mutex to protect file writes
header_written = False  # To track if the CSV header has been written
threshold = None    # Time threshold (UTC timestamp, one hour ago)

def worker(pool_address, subgraph_url, csv_filename):
    print("Thread spawned")
    global skip, first, done_event, skip_lock, file_lock, header_written, threshold
    while not done_event.is_set():
        # Reserve a skip value atomically.
        with skip_lock:
            current_skip = skip
            skip += first

        success = False
        swaps = None
        # Try fetching the batch using the reserved skip.
        while not success and not done_event.is_set():
            variables = {"first": first, "skip": current_skip, "pool": pool_address}
            payload = {"query": QUERY, "variables": variables}
            try:
                response = requests.post(subgraph_url, json=payload)
                if response.status_code != 200:
                    print(f"Error at skip {current_skip}: {response.text}")
                    raise Exception("Fetch error")
                result = response.json()
                swaps = result.get("data", {}).get("swaps", [])
                success = True
            except Exception as e:
                print(f"Thread error at skip {current_skip}, retrying after 5 seconds: {e}")
                time.sleep(5)  # Retry with the same current_skip value

        # If no data is returned, signal completion.
        if swaps is None or not swaps:
            done_event.set()
            break

        # Use the timestamp field from the fetched swaps.
        last_timestamp = int(swaps[-1]["timestamp"])
        print(f"Batch last timestamp (skip {current_skip}): {last_timestamp}")

        # If we've reached a record newer than our threshold, signal completion.
        if last_timestamp > threshold:
            done_event.set()

        # Immediately write this batch to the CSV file.
        with file_lock:
            with open(csv_filename, "a", newline="", encoding="utf-8") as f:
                df = pd.DataFrame(swaps)
                if not header_written:
                    df.to_csv(f, index=False, header=True)
                    header_written = True
                else:
                    df.to_csv(f, index=False, header=False)

def main():
    global skip, first, done_event, skip_lock, file_lock, header_written, threshold

    parser = argparse.ArgumentParser(description="Fetch Uniswap swaps with multiple threads")
    parser.add_argument("--threads", type=int, default=32, help="Number of threads (default: 8)")
    # ETH mainnet uniswap v3
    # parser.add_argument("--subgraph_url", type=str, default="https://gateway.thegraph.com/api/" + os.environ["THE_GRAPH_API_KEY"] + "/subgraphs/id/5zvR82QoaXYFyDEKLZ9t6v9adgnptxYpKpSbxtgVENFV", help="Subgraph URL")
    # base uniswap v3
    parser.add_argument("--subgraph_url", type=str, default="https://gateway.thegraph.com/api/" + os.environ["THE_GRAPH_API_KEY"] + "/subgraphs/id/HMuAwufqZ1YCRmzL2SfHTVkzZovC9VL2UAKhjvRqKiR1", help="Subgraph URL")
    parser.add_argument("--pool", type=str, required=True, help="Pool address")
    parser.add_argument("--output", type=str, required=True, help="Output CSV file path")
    args = parser.parse_args()

    num_threads = args.threads
    subgraph_url = args.subgraph_url
    pool_address = args.pool
    csv_filename = args.output

    # Resume mode: if the file exists, read it and set skip accordingly.
    if os.path.exists(csv_filename) and os.path.getsize(csv_filename) > 0:
        try:
            df_existing = pd.read_csv(csv_filename)
            df_existing["timestamp"] = pd.to_numeric(df_existing["timestamp"], errors="coerce")
            df_existing.sort_values("timestamp", inplace=True)
            last_timestamp = df_existing["timestamp"].iloc[-1]
            print(f"Resuming from last timestamp: {last_timestamp}")
            skip = len(df_existing)  # Assuming one row per fetched record.
            header_written = True   # CSV header already exists.
        except Exception as e:
            print(f"Error reading existing file: {e}. Starting fresh.")
            skip = 0
            header_written = False
    else:
        # Ensure the file exists.
        with open(csv_filename, "a", newline="", encoding="utf-8") as f:
            pass
        skip = 0
        header_written = False

    # Calculate threshold: one hour ago from current UTC time.
    current_time = int(datetime.datetime.utcnow().timestamp())
    threshold = current_time - 3600

    # Initialize synchronization primitives.
    done_event = threading.Event()
    skip_lock = threading.Lock()
    file_lock = threading.Lock()

    # Start worker threads.
    threads = []
    for i in range(num_threads):
        t = threading.Thread(target=worker, args=(pool_address, subgraph_url, csv_filename))
        threads.append(t)
        t.start()

    for t in threads:
        print("Thread joined")
        t.join()

    # After fetching, sort the CSV file by timestamp and write the sorted data.
    try:
        df = pd.read_csv(csv_filename)
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df.sort_values("timestamp", inplace=True)
        sorted_csv_filename = csv_filename.replace(".csv", "_sorted.csv")
        df.to_csv(sorted_csv_filename, index=False)
        print(f"Sorted data saved to {sorted_csv_filename}")
    except Exception as e:
        print(f"Error sorting CSV: {e}")

if __name__ == "__main__":
    main()

# mainnet wsteth/eth v3 0.01% (largest volume) 0x109830a1aaad605bbf02a9dfa7b0b92ec2fb7daa
# base wsteth/eth v3 0.01% (the only one) 0x20E068D76f9E90b90604500B84c7e19dCB923e7e