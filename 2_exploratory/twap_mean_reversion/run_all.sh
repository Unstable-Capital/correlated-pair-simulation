#!/bin/bash
# Regenerate all TWAP mean-reversion output: data, plots, and summaries.
#
# Usage:
#   bash 2_exploratory/twap_mean_reversion/run_all.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

# Use repo venv if available, otherwise fall back to python3
if [ -f "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON="$REPO_ROOT/.venv/bin/python"
else
    PYTHON=python3
fi

log() {
    echo "[$(date '+%H:%M:%S')] $*"
}

run_batch() {
    local label="$1"
    shift
    log "START: $label"
    local t_start=$(date +%s)
    $PYTHON "$SCRIPT_DIR/twap_batch.py" "$@"
    local t_end=$(date +%s)
    log "DONE:  $label — $(( t_end - t_start ))s"
    echo ""
}

run_summary() {
    local label="$1"
    local script="$2"
    shift 2
    log "START: $label"
    local t_start=$(date +%s)
    $PYTHON "$SCRIPT_DIR/$script" "$@"
    local t_end=$(date +%s)
    log "DONE:  $label — $(( t_end - t_start ))s"
    echo ""
}

T0=$(date +%s)
log "============================================================"
log "TWAP Mean-Reversion: Full Regeneration"
log "============================================================"

# --- Delete existing output ---
log "Deleting existing output directories..."
rm -rf "$SCRIPT_DIR"/output_price "$SCRIPT_DIR"/output_price_interpolate_lido "$SCRIPT_DIR"/output_price_base
log "Deleted."

# --- Shared parameters ---
THRESHOLDS="4 5 6 7 8 9 10"
DELAYS="0 1 2 3"
PLOT_DELAYS="1"  # only plot d1 (others have near-identical charts)

# Mainnet: day windows + sub-day block windows
MAINNET_DAYS="1 3 7 14 30 60 120"
MAINNET_BLOCKS="150 300 450 900 1800 3600"

# Base: same time-equivalent windows
# Day windows same as mainnet; sub-day scaled by 6x (2s vs 12s blocks)
BASE_DAYS="1 3 7 14 30 60 120"
BASE_BLOCKS="900 1800 2700 5400 10800 21600"

# --- Mainnet ---
run_batch "Mainnet (day windows)" \
    --twap-days $MAINNET_DAYS \
    --threshold-bps $THRESHOLDS \
    --exec-delay $DELAYS \
    --plot-delays $PLOT_DELAYS

run_batch "Mainnet (sub-day block windows)" \
    --window-blocks $MAINNET_BLOCKS \
    --threshold-bps $THRESHOLDS \
    --exec-delay $DELAYS \
    --plot-delays $PLOT_DELAYS

# --- Mainnet + Interpolated Lido ---
run_batch "Mainnet interpolate-lido (day windows)" \
    --interpolate-lido \
    --twap-days $MAINNET_DAYS \
    --threshold-bps $THRESHOLDS \
    --exec-delay $DELAYS \
    --plot-delays $PLOT_DELAYS

run_batch "Mainnet interpolate-lido (sub-day block windows)" \
    --interpolate-lido \
    --window-blocks $MAINNET_BLOCKS \
    --threshold-bps $THRESHOLDS \
    --exec-delay $DELAYS \
    --plot-delays $PLOT_DELAYS

# --- Base (single load per batch, windows processed sequentially) ---
run_batch "Base (day windows)" \
    --chain base \
    --twap-days $BASE_DAYS \
    --threshold-bps $THRESHOLDS \
    --exec-delay $DELAYS \
    --plot-delays $PLOT_DELAYS

run_batch "Base (sub-day block windows)" \
    --chain base \
    --window-blocks $BASE_BLOCKS \
    --threshold-bps $THRESHOLDS \
    --exec-delay $DELAYS \
    --plot-delays $PLOT_DELAYS

# --- Summaries ---
log "============================================================"
log "Running summaries"
log "============================================================"

run_summary "Strategy summary (mainnet)" \
    twap_summarize.py

run_summary "Quarterly summary (mainnet)" \
    twap_quarterly.py

run_summary "Strategy summary (base)" \
    twap_summarize.py --data-dir 2_exploratory/twap_mean_reversion/output_price_base/ratio_twap_trading_analysis \
                      --output-dir 2_exploratory/twap_mean_reversion/output_price_base/summarize_twap_strategies

run_summary "Quarterly summary (base)" \
    twap_quarterly.py --data-dir 2_exploratory/twap_mean_reversion/output_price_base/ratio_twap_trading_analysis \
                      --output-dir 2_exploratory/twap_mean_reversion/output_price_base/summarize_twap_strategies

T_END=$(date +%s)
log "============================================================"
log "ALL DONE — total $(( T_END - T0 ))s"
log "============================================================"
