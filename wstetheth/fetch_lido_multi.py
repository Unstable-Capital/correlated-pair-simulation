import os
import requests
import threading
import time
import datetime
import pandas as pd
import argparse

# GraphQL query for Lido transfers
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

# Global variables for coordinating threads
skip = 0            # Next batch offset
first = 1000        # Batch size for each request
done_event = None   # Will be a threading.Event (thread-safe)
skip_lock = None    # Mutex to protect access to 'skip'
file_lock = None    # Mutex to protect file writes
header_written = False  # To know if CSV header has been written
threshold = None    # Time threshold (UTC timestamp, one hour ago)

def worker(pool_address, subgraph_url, csv_filename):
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
            variables = {"first": first, "skip": current_skip}
            payload = {"query": QUERY, "variables": variables}
            try:
                response = requests.post(subgraph_url, json=payload)
                if response.status_code != 200:
                    print(f"Error at skip {current_skip}: {response.text}")
                    raise Exception("Fetch error")
                result = response.json()
                swaps = result.get("data", {}).get("lidoTransfers", [])
                success = True  # Successful fetch; keep the reserved skip value.
            except Exception as e:
                print(f"Thread error at skip {current_skip}, retrying after 5 seconds: {e}")
                time.sleep(5)  # Simply retry with the same current_skip value

        # If no data is returned, then we are done.
        if swaps is None or not swaps:
            done_event.set()
            break

        last_timestamp = int(swaps[-1]["blockTime"])
        print(f"Batch last timestamp (skip {current_skip}): {last_timestamp}")

        # If we've reached a record newer than our threshold, signal completion.
        if last_timestamp > threshold:
            done_event.set()

        # Immediately write this batch to the CSV file.
        with file_lock:
            # Open in append mode; write header only if it hasn't been written.
            with open(csv_filename, "a", newline="", encoding="utf-8") as f:
                df = pd.DataFrame(swaps)
                if not header_written:
                    df.to_csv(f, index=False, header=True)
                    header_written = True
                else:
                    df.to_csv(f, index=False, header=False)

def main():
    global skip, first, done_event, skip_lock, file_lock, header_written, threshold

    parser = argparse.ArgumentParser(description="Fetch Lido transfers with multiple threads")
    parser.add_argument("--threads", type=int, default=8, help="Number of threads (default: 8)")
    parser.add_argument("--subgraph_url", type=str, required=True, help="Subgraph URL")
    args = parser.parse_args()

    num_threads = args.threads
    subgraph_url = args.subgraph_url
    csv_filename = "transfer_data_lido.csv"

    # Resume mode: if the file exists, read it and set skip accordingly.
    if os.path.exists(csv_filename) and os.path.getsize(csv_filename) > 0:
        try:
            df_existing = pd.read_csv(csv_filename)
            df_existing["blockTime"] = pd.to_numeric(df_existing["blockTime"], errors="coerce")
            df_existing.sort_values("blockTime", inplace=True)
            last_blocktime = df_existing["blockTime"].iloc[-1]
            print(f"Resuming from last blockTime: {last_blocktime}")
            skip = len(df_existing)  # Assuming one row per fetched record.
            header_written = True   # Header already exists in the file.
        except Exception as e:
            print(f"Error reading existing file: {e}. Starting fresh.")
            skip = 0
            header_written = False
    else:
        # Ensure the file exists without clearing it if you plan to resume.
        with open(csv_filename, "a", newline="", encoding="utf-8") as f:
            pass
        skip = 0
        header_written = False

    # Calculate threshold: one hour ago from current UTC time.
    current_time = int(datetime.datetime.utcnow().timestamp())
    threshold = current_time - 3600

    # Initialize synchronization primitives.
    done_event = threading.Event()  # Already thread-safe; no extra mutex needed.
    skip_lock = threading.Lock()
    file_lock = threading.Lock()

    # Start worker threads.
    threads = []
    for i in range(num_threads):
        t = threading.Thread(target=worker, args=("pool_address", subgraph_url, csv_filename))
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    # After fetching, read the CSV file, sort it by blockTime, and write the sorted data.
    try:
        df = pd.read_csv(csv_filename)
        df["blockTime"] = pd.to_numeric(df["blockTime"], errors="coerce")
        df.sort_values("blockTime", inplace=True)
        sorted_csv_filename = "transfer_data_lido_sorted.csv"
        df.to_csv(sorted_csv_filename, index=False)
        print(f"Sorted data saved to {sorted_csv_filename}")
    except Exception as e:
        print(f"Error sorting CSV: {e}")

if __name__ == "__main__":
    main()
