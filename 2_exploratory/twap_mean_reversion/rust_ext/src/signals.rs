use crate::types::*;

/// Per-config mutable state for the signal/trade state machine.
struct ConfigState {
    config: Config,
    // Trading state
    position: Option<Direction>,
    entry_block_idx: usize,
    entry_ratio: f64,
    entry_mid_price: f64,
    entry_twap: f64,
    // Signal zone tracking
    in_signal_zone: Option<Direction>,
    signal_start_idx: usize,
    signal_start_ratio: f64,
    signal_start_twap: f64,
    // Results
    trades: Vec<Trade>,
    entry_signals: Vec<EntrySignal>,
    block_signal_count: usize,
}

impl ConfigState {
    fn new(config: Config) -> Self {
        Self {
            config,
            position: None,
            entry_block_idx: 0,
            entry_ratio: 0.0,
            entry_mid_price: 0.0,
            entry_twap: 0.0,
            in_signal_zone: None,
            signal_start_idx: 0,
            signal_start_ratio: 0.0,
            signal_start_twap: 0.0,
            trades: Vec::new(),
            entry_signals: Vec::new(),
            block_signal_count: 0,
        }
    }

    fn into_result(self) -> ConfigResult {
        ConfigResult {
            config: self.config,
            trades: self.trades,
            entry_signals: self.entry_signals,
            block_signal_count: self.block_signal_count,
        }
    }
}

/// Run signal detection and trade simulation for multiple configs in a single pass.
///
/// This iterates over all blocks once, updating each config's state machine per block.
/// Signal detection uses ratio vs TWAP. Return calculation uses mid_price.
/// exec_delay: signal detected at block i, execution price from block min(i+delay, n-1).
pub fn run_multi_config(
    block_numbers: &[i64],
    ratios: &[f64],
    mid_prices: &[f64],
    timestamps: &[i64],
    twap: &[f64],
    configs: Vec<Config>,
) -> Vec<ConfigResult> {
    let n = ratios.len();
    let mut states: Vec<ConfigState> = configs.into_iter().map(ConfigState::new).collect();

    for i in 1..n {
        if twap[i].is_nan() {
            continue;
        }

        let current_ratio = ratios[i];
        let current_twap = twap[i];

        for state in states.iter_mut() {
            let threshold = state.config.threshold_bps / 10000.0;
            let upper_band = current_twap * (1.0 + threshold);
            let lower_band = current_twap * (1.0 - threshold);
            let exec_delay = state.config.exec_delay;

            let is_above = current_ratio > upper_band;
            let is_below = current_ratio < lower_band;

            // Count block signals
            if is_above || is_below {
                state.block_signal_count += 1;
            }

            // --- Entry signal tracking ---
            match state.in_signal_zone {
                None => {
                    if is_above {
                        state.in_signal_zone = Some(Direction::Short);
                        state.signal_start_idx = i;
                        state.signal_start_ratio = current_ratio;
                        state.signal_start_twap = current_twap;
                    } else if is_below {
                        state.in_signal_zone = Some(Direction::Long);
                        state.signal_start_idx = i;
                        state.signal_start_ratio = current_ratio;
                        state.signal_start_twap = current_twap;
                    }
                }
                Some(Direction::Short) => {
                    if !is_above {
                        // Exited above zone
                        state.entry_signals.push(EntrySignal {
                            entry_block_idx: state.signal_start_idx,
                            exit_block_idx: i,
                            entry_block: block_numbers[state.signal_start_idx],
                            exit_block: block_numbers[i],
                            entry_timestamp: timestamps[state.signal_start_idx],
                            exit_timestamp: timestamps[i],
                            entry_ratio: state.signal_start_ratio,
                            exit_ratio: current_ratio,
                            entry_twap: state.signal_start_twap,
                            exit_twap: current_twap,
                            direction: Direction::Short,
                            mean_reverted: current_ratio <= current_twap,
                        });
                        state.in_signal_zone = None;
                        // Check immediate entry into opposite zone
                        if is_below {
                            state.in_signal_zone = Some(Direction::Long);
                            state.signal_start_idx = i;
                            state.signal_start_ratio = current_ratio;
                            state.signal_start_twap = current_twap;
                        }
                    }
                }
                Some(Direction::Long) => {
                    if !is_below {
                        // Exited below zone
                        state.entry_signals.push(EntrySignal {
                            entry_block_idx: state.signal_start_idx,
                            exit_block_idx: i,
                            entry_block: block_numbers[state.signal_start_idx],
                            exit_block: block_numbers[i],
                            entry_timestamp: timestamps[state.signal_start_idx],
                            exit_timestamp: timestamps[i],
                            entry_ratio: state.signal_start_ratio,
                            exit_ratio: current_ratio,
                            entry_twap: state.signal_start_twap,
                            exit_twap: current_twap,
                            direction: Direction::Long,
                            mean_reverted: current_ratio >= current_twap,
                        });
                        state.in_signal_zone = None;
                        // Check immediate entry into opposite zone
                        if is_above {
                            state.in_signal_zone = Some(Direction::Short);
                            state.signal_start_idx = i;
                            state.signal_start_ratio = current_ratio;
                            state.signal_start_twap = current_twap;
                        }
                    }
                }
            }

            // --- Trading logic ---
            match state.position {
                None => {
                    if is_above {
                        let exec_idx = (i + exec_delay).min(n - 1);
                        state.position = Some(Direction::Short);
                        state.entry_block_idx = i;
                        state.entry_ratio = current_ratio;
                        state.entry_mid_price = mid_prices[exec_idx];
                        state.entry_twap = current_twap;
                    } else if is_below {
                        let exec_idx = (i + exec_delay).min(n - 1);
                        state.position = Some(Direction::Long);
                        state.entry_block_idx = i;
                        state.entry_ratio = current_ratio;
                        state.entry_mid_price = mid_prices[exec_idx];
                        state.entry_twap = current_twap;
                    }
                }
                Some(Direction::Short) => {
                    if current_ratio <= current_twap {
                        let exec_idx = (i + exec_delay).min(n - 1);
                        let exit_mid_price = mid_prices[exec_idx];
                        let bps_return = (state.entry_mid_price - exit_mid_price)
                            / state.entry_mid_price
                            * 10000.0;

                        state.trades.push(Trade {
                            entry_block_idx: state.entry_block_idx,
                            exit_block_idx: i,
                            entry_block: block_numbers[state.entry_block_idx],
                            exit_block: block_numbers[i],
                            entry_timestamp: timestamps[state.entry_block_idx],
                            exit_timestamp: timestamps[i],
                            entry_ratio: state.entry_ratio,
                            exit_ratio: current_ratio,
                            entry_mid_price: state.entry_mid_price,
                            exit_mid_price,
                            entry_twap: state.entry_twap,
                            exit_twap: current_twap,
                            direction: Direction::Short,
                            bps_return,
                            duration_seconds: timestamps[i] - timestamps[state.entry_block_idx],
                        });
                        state.position = None;
                    }
                }
                Some(Direction::Long) => {
                    if current_ratio >= current_twap {
                        let exec_idx = (i + exec_delay).min(n - 1);
                        let exit_mid_price = mid_prices[exec_idx];
                        let bps_return = (exit_mid_price - state.entry_mid_price)
                            / state.entry_mid_price
                            * 10000.0;

                        state.trades.push(Trade {
                            entry_block_idx: state.entry_block_idx,
                            exit_block_idx: i,
                            entry_block: block_numbers[state.entry_block_idx],
                            exit_block: block_numbers[i],
                            entry_timestamp: timestamps[state.entry_block_idx],
                            exit_timestamp: timestamps[i],
                            entry_ratio: state.entry_ratio,
                            exit_ratio: current_ratio,
                            entry_mid_price: state.entry_mid_price,
                            exit_mid_price,
                            entry_twap: state.entry_twap,
                            exit_twap: current_twap,
                            direction: Direction::Long,
                            bps_return,
                            duration_seconds: timestamps[i] - timestamps[state.entry_block_idx],
                        });
                        state.position = None;
                    }
                }
            }
        }
    }

    states.into_iter().map(|s| s.into_result()).collect()
}
