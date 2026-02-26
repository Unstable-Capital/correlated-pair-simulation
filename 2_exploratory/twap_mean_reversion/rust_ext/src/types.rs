use pyo3::prelude::*;
use pyo3::types::PyDict;

#[derive(Clone, Debug)]
pub struct Config {
    pub threshold_bps: f64,
    pub exec_delay: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Direction {
    Long,
    Short,
}

impl Direction {
    pub fn as_str(&self) -> &'static str {
        match self {
            Direction::Long => "long",
            Direction::Short => "short",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Trade {
    pub entry_block_idx: usize,
    pub exit_block_idx: usize,
    pub entry_block: i64,
    pub exit_block: i64,
    pub entry_timestamp: i64,
    pub exit_timestamp: i64,
    pub entry_ratio: f64,
    pub exit_ratio: f64,
    pub entry_mid_price: f64,
    pub exit_mid_price: f64,
    pub entry_twap: f64,
    pub exit_twap: f64,
    pub direction: Direction,
    pub bps_return: f64,
    pub duration_seconds: i64,
}

impl Trade {
    pub fn to_pydict<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        let dict = PyDict::new(py);
        dict.set_item("entry_block_idx", self.entry_block_idx).unwrap();
        dict.set_item("exit_block_idx", self.exit_block_idx).unwrap();
        dict.set_item("entry_block", self.entry_block).unwrap();
        dict.set_item("exit_block", self.exit_block).unwrap();
        dict.set_item("entry_timestamp", self.entry_timestamp).unwrap();
        dict.set_item("exit_timestamp", self.exit_timestamp).unwrap();
        dict.set_item("entry_ratio", self.entry_ratio).unwrap();
        dict.set_item("exit_ratio", self.exit_ratio).unwrap();
        dict.set_item("entry_mid_price", self.entry_mid_price).unwrap();
        dict.set_item("exit_mid_price", self.exit_mid_price).unwrap();
        dict.set_item("entry_twap", self.entry_twap).unwrap();
        dict.set_item("exit_twap", self.exit_twap).unwrap();
        dict.set_item("direction", self.direction.as_str()).unwrap();
        dict.set_item("bps_return", self.bps_return).unwrap();
        dict.set_item("duration_seconds", self.duration_seconds).unwrap();
        dict
    }
}

#[derive(Clone, Debug)]
pub struct EntrySignal {
    pub entry_block_idx: usize,
    pub exit_block_idx: usize,
    pub entry_block: i64,
    pub exit_block: i64,
    pub entry_timestamp: i64,
    pub exit_timestamp: i64,
    pub entry_ratio: f64,
    pub exit_ratio: f64,
    pub entry_twap: f64,
    pub exit_twap: f64,
    pub direction: Direction,
    pub mean_reverted: bool,
}

impl EntrySignal {
    pub fn to_pydict<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        let dict = PyDict::new(py);
        dict.set_item("entry_block_idx", self.entry_block_idx).unwrap();
        dict.set_item("exit_block_idx", self.exit_block_idx).unwrap();
        dict.set_item("entry_block", self.entry_block).unwrap();
        dict.set_item("exit_block", self.exit_block).unwrap();
        dict.set_item("entry_timestamp", self.entry_timestamp).unwrap();
        dict.set_item("exit_timestamp", self.exit_timestamp).unwrap();
        dict.set_item("entry_ratio", self.entry_ratio).unwrap();
        dict.set_item("exit_ratio", self.exit_ratio).unwrap();
        dict.set_item("entry_twap", self.entry_twap).unwrap();
        dict.set_item("exit_twap", self.exit_twap).unwrap();
        dict.set_item("direction", self.direction.as_str()).unwrap();
        dict.set_item("mean_reverted", self.mean_reverted).unwrap();
        dict
    }
}

#[derive(Clone, Debug)]
pub struct ConfigResult {
    pub config: Config,
    pub trades: Vec<Trade>,
    pub entry_signals: Vec<EntrySignal>,
    pub block_signal_count: usize,
}
