#!/usr/bin/env python3
"""
Consolidated utility functions for trading simulations.

Includes:
- Data processing (gasprice extraction, timestamps)
- Trade statistics and plotting
- Etherscan ABI fetching
- Web3 contract utilities
"""
import os
import json
import datetime
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ============================================================================
# Data Processing Utilities
# ============================================================================

def extract_gasprice(tx_str):
    """
    Extract gasPrice from a transaction field string.
    Expected format: "{'blockNumber': '15414619', 'gasPrice': '4921352107', ...}"
    """
    try:
        tx_dict = json.loads(tx_str.replace("'", '"'))
        return int(tx_dict.get("gasPrice", 0))
    except Exception:
        return np.nan


def get_current_hour_timestamp():
    """Get Unix timestamp for the start of the current hour (UTC)."""
    now = datetime.datetime.now(datetime.timezone.utc)
    start_of_hour = now.replace(minute=0, second=0, microsecond=0)
    return int(start_of_hour.timestamp())


def unix_to_datetime(timestamp):
    """Convert Unix timestamp to datetime."""
    return datetime.datetime.fromtimestamp(timestamp, tz=datetime.timezone.utc)


def datetime_to_unix(dt):
    """Convert datetime to Unix timestamp."""
    return int(dt.timestamp())


# ============================================================================
# Trade Statistics Utilities
# ============================================================================

def print_trade_statistics(trades, trading_period_minutes):
    """
    Calculate and print trade statistics.
    Returns a dictionary of statistics.
    """
    total_trades = len(trades)
    trading_days = trading_period_minutes / (60 * 24)
    avg_trades_per_day = total_trades / trading_days if trading_days > 0 else 0
    hit_rate = np.mean([1 if t['trade percentage return'] > 0 else 0 for t in trades]) * 100 if total_trades > 0 else 0
    avg_holding = np.mean([t['holding period'] for t in trades]) if total_trades > 0 else 0
    trades_per_year = avg_trades_per_day * 365
    avg_return = np.mean([t['trade percentage return'] / 100 for t in trades]) if total_trades > 0 else 0
    annualized_return = avg_return * trades_per_year
    stats = {
        "Total trades": total_trades,
        "Average trades per day": avg_trades_per_day,
        "Hit rate (% positive trades)": hit_rate,
        "Average holding period (minutes)": avg_holding,
        "Annualized return (%)": annualized_return * 100
    }
    for key, value in stats.items():
        print(f"{key}: {value}")
    return stats


def plot_trading_signals(trading_data, trades, output_file, args, stats,
                         price_column='ratio', y_label='Ratio (lido_price/uniswap_price)',
                         buy_price_key='buy ratio', sell_price_key='sell ratio'):
    """
    Create a line plot of the price/ratio with buy (green) and sell (red) markers.
    Saves the figure to the specified output file.
    """
    plt.figure(figsize=(12, 6))
    plt.plot(trading_data.index, trading_data[price_column], label=y_label, linewidth=0.5)
    for i, trade in enumerate(trades):
        plt.plot(trade['buy time'], trade[buy_price_key], 'go', markersize=4, label='Buy Signal' if i == 0 else "")
        plt.plot(trade['sell time'], trade[sell_price_key], 'ro', markersize=4, label='Sell Signal' if i == 0 else "")
    plt.xlabel('Time')
    plt.ylabel(y_label)

    # Build title with descriptive parameter names
    horizon = getattr(args, 'A', getattr(args, 'horizon', '?'))
    upper_pct = getattr(args, 'B', getattr(args, 'upper_pct', '?'))
    lower_pct = getattr(args, 'C', getattr(args, 'lower_pct', '?'))
    strategy = getattr(args, 'strategy', 'percentile')

    title = (f"Trading Signals: {strategy}\n"
             f"Horizon={horizon}d, Upper={upper_pct}th pct, Lower={lower_pct}th pct\n"
             f"Period: {trading_data.index.min().strftime('%Y-%m-%d')} to {trading_data.index.max().strftime('%Y-%m-%d')}")
    plt.title(title, fontsize=10)
    plt.legend(loc='upper right')
    stats_str = "\n".join([f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}"
                            for k, v in stats.items()])
    plt.text(0.01, 0.01, stats_str, transform=plt.gca().transAxes, fontsize=6,
             verticalalignment='bottom', bbox=dict(facecolor='white', alpha=0.5))
    plt.tight_layout()
    plt.savefig(output_file, format='pdf')
    plt.close()


def save_trades_with_stats(trades, stats, csv_file):
    """Save trades to CSV and append statistics."""
    trades_df = pd.DataFrame(trades)
    trades_df.to_csv(csv_file, index=False)
    print("Trades dataset:")
    print(trades_df)

    with open(csv_file, 'a') as f:
        f.write("\n\n")
        for key, value in stats.items():
            f.write(f"{key},{value}\n")

    return trades_df


# ============================================================================
# Etherscan ABI Utilities
# ============================================================================

ABI_ENDPOINT = 'https://api.etherscan.io/api?module=contract&action=getabi&address='
ETHERSCAN_API_KEY = os.getenv('ETHERSCAN_API_KEY', "")

_abi_cache_dir = "abis"
_abi_cache_file = "abis/cached_abis.json"


def _ensure_abi_cache_dir():
    """Ensure ABI cache directory exists."""
    if not os.path.exists(_abi_cache_dir):
        os.makedirs(_abi_cache_dir)


def fetch_abi(contract_address, retry=0, max_retries=1):
    """
    Fetch ABI for a contract address from Etherscan.
    Does NOT follow proxies.
    """
    try:
        url = f"{ABI_ENDPOINT}{contract_address}&apikey={ETHERSCAN_API_KEY}"
        response = requests.get(url, timeout=20)
    except requests.exceptions.ReadTimeout:
        if retry < max_retries:
            print("Timeout, retrying...")
            return fetch_abi(contract_address, retry + 1, max_retries)
        print(f"Failed to get ABI after {retry} retries")
        return None
    except Exception as e:
        print(f"Failed to get {contract_address} from Etherscan: {e}")
        return None

    try:
        response_json = response.json()
        return json.loads(response_json['result'])
    except Exception as e:
        if retry < max_retries:
            print(f"JSON error, retrying...")
            return fetch_abi(contract_address, retry + 1, max_retries)
        print(f"Failed to parse ABI for {contract_address}: {e}")
        return None


def get_cached_abi(contract_address, abi_keyword=""):
    """Get ABI from cache, or fetch from Etherscan if not cached."""
    _ensure_abi_cache_dir()

    try:
        with open(_abi_cache_file) as f:
            cache = json.load(f)
    except Exception:
        cache = {}

    search_key = abi_keyword or contract_address
    abi = cache.get(search_key)

    if not abi:
        abi = fetch_abi(search_key)
        if abi is not None:
            cache[search_key] = abi
            with open(_abi_cache_file, 'w') as f:
                json.dump(cache, f, indent=2)

    return abi


def set_abi(contract_address, abi, overwrite=True):
    """Explicitly add a contract ABI to the cache."""
    _ensure_abi_cache_dir()

    try:
        with open(_abi_cache_file) as f:
            cache = json.load(f)
    except Exception:
        cache = {}

    if contract_address not in cache or overwrite:
        cache[contract_address] = abi
        with open(_abi_cache_file, 'w') as f:
            json.dump(cache, f, indent=2)


def get_event_args(contract_address, target_events='all', abi_keyword=''):
    """Get list of events and their arguments from the ABI."""
    abi = get_cached_abi(contract_address, abi_keyword)

    events = [obj for obj in abi if obj['type'] == 'event']
    if target_events != 'all':
        events = [e for e in events if e['name'] in target_events]

    event_names = list(set(e['name'] for e in events))
    event_args = list(set(inp['name'] for e in events for inp in e['inputs']))

    return event_names, event_args


# ============================================================================
# Web3 Utilities (require web3 to be installed)
# ============================================================================

def create_contract(web3, address):
    """Create a contract object from address (auto-fetches ABI)."""
    abi = get_cached_abi(address)
    return web3.eth.contract(address, abi=abi)


def get_proxy_implementation(web3, address):
    """
    Check if a contract is a proxy and return the implementation address.
    Supports EIP-1967, OpenZeppelin, and UUPS proxy patterns.
    """
    storage_locations = [
        "0x360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc",  # EIP-1967 implementation
        "0xa3f0ad74e5423aebfd80d3ef4346578335a9a72aeaee59ff6cb3582b35133d50",  # EIP-1967 beacon
        "0x7050c9e0f4ca769c69bd3a8ef740bc37934f8e2c036e5a723fd8ee048ed3f8c3",  # OpenZeppelin
        "0xc5f16f0fcc639fa48a6947836d9850f504798523bf8c9a3a87d5876cf622bcf7",  # UUPS (PROXIABLE)
        "0x5f3b5dfeb7b28cdbd7faba78963ee202a494e2a2cc8c9978d5e30d2aebb8c197",  # TrueBlocks
    ]

    impl_addr = None
    for slot in storage_locations:
        try:
            data = web3.eth.get_storage_at(address, slot)
            addr = "0x" + data.hex()[-40:]
            addr = web3.to_checksum_address(addr)

            if int(addr, 16) != 0:
                if slot == storage_locations[1]:  # Beacon proxy
                    beacon_abi = '[{"inputs":[],"name":"implementation","outputs":[{"internalType":"address","name":"","type":"address"}],"stateMutability":"view","type":"function"}]'
                    beacon = web3.eth.contract(address=addr, abi=beacon_abi)
                    impl = beacon.functions.implementation().call()
                    if impl and int(impl, 16) != 0:
                        addr = web3.to_checksum_address(impl)
                impl_addr = addr
                break
        except Exception as e:
            print(f"Error reading storage at {slot}: {e}")

    if impl_addr is None or int(impl_addr, 16) == 0:
        return address  # Not a proxy

    abi = get_cached_abi(impl_addr)
    set_abi(address, abi)
    return impl_addr


if __name__ == "__main__":
    print(f"Current hour timestamp: {get_current_hour_timestamp()}")
    test_str = "{'gasPrice': '1000000000'}"
    print(f"Extract gasprice test: {extract_gasprice(test_str)}")
