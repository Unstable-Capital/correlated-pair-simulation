# Sample Lido transfers data:
# balanceAfterDecrease,balanceAfterIncrease,block,blockTime,from,id,logIndex,shares,sharesAfterDecrease,sharesAfterIncrease,sharesBeforeDecrease,sharesBeforeIncrease,to,totalPooledEther,totalShares,transactionHash,transactionIndex,value

# Sample Uniswap V3 swap data:
# amount0,amount1,amountUSD,id,logIndex,origin,recipient,sender,sqrtPriceX96,tick,timestamp,token0,token1,transaction
import pandas as pd
import numpy as np
import json
import datetime

def extract_gasprice(tx_str):
    """
    Extracts gasPrice from a transaction field (given as a string).
    Expected format:
    "{'blockNumber': '15414619', 'gasPrice': '4921352107', 'gasUsed': '347172', 'id': '...'}"
    """
    try:
        tx_dict = json.loads(tx_str.replace("'", '"'))
        return int(tx_dict.get("gasPrice", 0))
    except Exception:
        return np.nan

def process_uniswap(file_path):
    # Load the Uniswap swaps CSV.
    df = pd.read_csv(file_path)
    
    # Convert the timestamp field to integer.
    df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce').astype(int)
    
    # Create a "minute" column by flooring the timestamp to the nearest minute.
    df['minute'] = (df['timestamp'] // 60) * 60
    
    # Extract gasprice from the "transaction" column.
    df['gasprice'] = df['transaction'].apply(extract_gasprice)
    
    # Convert amount0 and amount1 to numeric and take the absolute value.
    df['amount0'] = pd.to_numeric(df['amount0'], errors='coerce').abs()
    df['amount1'] = pd.to_numeric(df['amount1'], errors='coerce').abs()
    
    # Group by minute and aggregate:
    # - Sum the amounts for amount0, amount1, and amountUSD.
    # - Take the mean for gasprice.
    agg = df.groupby('minute').agg({
        'amount0': 'sum',
        'amount1': 'sum',
        'amountUSD': 'sum',
        'gasprice': 'mean'
    }).reset_index()
    
    # Calculate uniswap_price as (sum(amount1) / sum(amount0)).
    agg['uniswap_price'] = agg['amount0'] / agg['amount1']
    
    # Convert the minute (Unix timestamp) into a datetime index.
    agg['datetime'] = pd.to_datetime(agg['minute'], unit='s')
    agg.set_index('datetime', inplace=True)
    
    # Create a complete date range for every minute.
    start = agg.index.min()
    end = agg.index.max()
    all_minutes = pd.date_range(start=start, end=end, freq='T')  # 'T' stands for minute frequency
    
    # Reindex to ensure every minute is represented.
    agg = agg.reindex(all_minutes)
    
    # For minutes with no transactions, set aggregated volumes to 0.
    agg['amount0'] = agg['amount0'].fillna(0)
    agg['amount1'] = agg['amount1'].fillna(0)
    agg['amountUSD'] = agg['amountUSD'].fillna(0)
    
    # For uniswap_price, forward-fill missing values.
    agg['uniswap_price'] = agg['uniswap_price'].fillna(method='ffill')
    # For gasprice, also forward-fill missing values.
    agg['gasprice'] = agg['gasprice'].fillna(method='ffill')
    
    # Create a "timestamp" column (minute-level Unix timestamp) from the index.
    agg['timestamp'] = agg.index.astype(np.int64) // 10**9
    
    # Keep and rename the desired columns.
    uniswap_df = agg[['timestamp', 'uniswap_price', 'amount0', 'amount1', 'amountUSD', 'gasprice']] \
        .rename(columns={
            'amount0': 'uniswap_amount0',
            'amount1': 'uniswap_amount1',
            'amountUSD': 'uniswap_amountUSD',
            'gasprice': 'uniswap_gasprice'
        }).reset_index(drop=True)
    
    return uniswap_df

def process_lido(file_path):
    # Load the Lido transfers CSV.
    df = pd.read_csv(file_path)
    # Convert blockTime to integer.
    df['blockTime'] = pd.to_numeric(df['blockTime'], errors='coerce').astype(int)
    # Create a "minute" column by flooring blockTime.
    df['minute'] = (df['blockTime'] // 60) * 60
    
    # Convert totalPooledEther and totalShares to numeric values.
    df['totalPooledEther'] = pd.to_numeric(df['totalPooledEther'], errors='coerce')
    df['totalShares'] = pd.to_numeric(df['totalShares'], errors='coerce')
    
    # Compute lido_price as totalPooledEther/totalShares.
    df['lido_price'] = df['totalPooledEther'] / df['totalShares']
    
    # For each minute, take the last lido_price (assuming data is sorted by blockTime).
    agg = df.sort_values('blockTime').groupby('minute').agg({'lido_price': 'last'}).reset_index()
    
    # Convert the minute to a datetime index.
    agg['datetime'] = pd.to_datetime(agg['minute'], unit='s')
    agg.set_index('datetime', inplace=True)
    
    # Create a complete minute-level date range.
    start = agg.index.min()
    end = agg.index.max()
    all_minutes = pd.date_range(start=start, end=end, freq='T')
    agg = agg.reindex(all_minutes)
    
    # Forward-fill missing lido_price values.
    agg['lido_price'] = agg['lido_price'].fillna(method='ffill')
    agg['timestamp'] = agg.index.astype(np.int64) // 10**9
    
    lido_df = agg[['timestamp', 'lido_price']].reset_index(drop=True)
    return lido_df

def main():
    # File paths for the raw CSV data.
    uniswap_file = "wsteth_eth_v3_base_002_0x20E068D76f9E90b90604500B84c7e19dCB923e7e_sorted.csv"  # Replace with your Uniswap CSV file path.
    lido_file = "transfer_data_lido_sorted.csv"             # Replace with your Lido transfers CSV file path.
    
    # Process the Uniswap and Lido data.
    uniswap_df = process_uniswap(uniswap_file)
    lido_df = process_lido(lido_file)
    
    # Determine the overlapping time interval.
    start_ts = max(uniswap_df['timestamp'].min(), lido_df['timestamp'].min())
    end_ts = min(uniswap_df['timestamp'].max(), lido_df['timestamp'].max())
    
    # Filter both dataframes to the intersection of their timestamp ranges.
    uniswap_df = uniswap_df[(uniswap_df['timestamp'] >= start_ts) & (uniswap_df['timestamp'] <= end_ts)]
    lido_df = lido_df[(lido_df['timestamp'] >= start_ts) & (lido_df['timestamp'] <= end_ts)]
    
    # Merge the two dataframes on the "timestamp" column.
    merged = pd.merge(uniswap_df, lido_df, on='timestamp', how='inner')
    merged.sort_values('timestamp', inplace=True)
    
    # Save the combined minute-level data to a CSV file.
    merged.to_csv("minute_level_wsteth_eth_lido_uniswap_base.csv", index=False)
    
    print("First few rows of the combined data:")
    print(merged.head())

if __name__ == "__main__":
    main()
