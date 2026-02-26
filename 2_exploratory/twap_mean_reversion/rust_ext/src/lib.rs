mod signals;
mod twap;
mod types;

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use types::Config;

/// Compute rolling TWAP with 1st/99th percentile outlier removal.
///
/// No downsampling — exact TWAP at every block.
///
/// Args:
///     ratios: forward-filled ratio values (one per block)
///     window_blocks: number of blocks in the rolling window
///
/// Returns:
///     numpy array of TWAP values (NaN for first window_blocks-1 positions)
#[pyfunction]
fn compute_twap<'py>(
    py: Python<'py>,
    ratios: PyReadonlyArray1<'py, f64>,
    window_blocks: usize,
) -> Bound<'py, PyArray1<f64>> {
    let ratios_slice = ratios.as_slice().unwrap();
    let result = twap::compute_twap_array(ratios_slice, window_blocks);
    PyArray1::from_vec(py, result)
}

/// Compute TWAPs for multiple window sizes in parallel using rayon.
///
/// Args:
///     ratios: forward-filled ratio values (one per block)
///     window_blocks_list: list of window sizes to compute
///
/// Returns:
///     list of numpy arrays, one per window size (same order as input)
#[pyfunction]
fn compute_twap_batch<'py>(
    py: Python<'py>,
    ratios: PyReadonlyArray1<'py, f64>,
    window_blocks_list: Vec<usize>,
) -> Vec<Bound<'py, PyArray1<f64>>> {
    let ratios_slice = ratios.as_slice().unwrap();

    // Release the GIL during CPU-bound parallel computation
    let results: Vec<Vec<f64>> = py.allow_threads(|| {
        window_blocks_list
            .par_iter()
            .map(|&w| twap::compute_twap_array(ratios_slice, w))
            .collect()
    });

    // Convert to numpy arrays (must be done on the Python thread, with GIL)
    results
        .into_iter()
        .map(|r| PyArray1::from_vec(py, r))
        .collect()
}

/// Run signal detection and trade simulation for multiple configs.
///
/// All configs sharing the same TWAP are processed in a single pass over the data.
///
/// Args:
///     block_numbers: block number for each position
///     ratios: forward-filled ratio values
///     mid_prices: forward-filled Uniswap mid prices
///     timestamps: forward-filled timestamps
///     twap: pre-computed TWAP array (from compute_twap)
///     configs: list of dicts with keys 'threshold_bps' (float) and 'exec_delay' (int)
///
/// Returns:
///     list of dicts, one per config, with keys:
///       - 'threshold_bps', 'exec_delay': config params
///       - 'trades': list of trade dicts
///       - 'entry_signals': list of entry signal dicts
///       - 'block_signal_count': int
#[pyfunction]
fn run_batch<'py>(
    py: Python<'py>,
    block_numbers: PyReadonlyArray1<'py, i64>,
    ratios: PyReadonlyArray1<'py, f64>,
    mid_prices: PyReadonlyArray1<'py, f64>,
    timestamps: PyReadonlyArray1<'py, i64>,
    twap: PyReadonlyArray1<'py, f64>,
    configs: Vec<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyList>> {
    let blocks = block_numbers.as_slice().unwrap();
    let ratios = ratios.as_slice().unwrap();
    let prices = mid_prices.as_slice().unwrap();
    let ts = timestamps.as_slice().unwrap();
    let twap_vals = twap.as_slice().unwrap();

    // Parse configs from Python dicts
    let mut rust_configs: Vec<Config> = Vec::with_capacity(configs.len());
    for (i, d) in configs.iter().enumerate() {
        let threshold_bps: f64 = d
            .get_item("threshold_bps")?
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(
                format!("config[{}] missing 'threshold_bps'", i)
            ))?
            .extract()?;
        let exec_delay: usize = d
            .get_item("exec_delay")?
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(
                format!("config[{}] missing 'exec_delay'", i)
            ))?
            .extract()?;
        rust_configs.push(Config { threshold_bps, exec_delay });
    }

    // Run multi-config signal/trade loop
    let results = signals::run_multi_config(blocks, ratios, prices, ts, twap_vals, rust_configs);

    // Convert results to Python
    let py_results = PyList::empty(py);
    for cr in results {
        let result_dict = PyDict::new(py);
        result_dict.set_item("threshold_bps", cr.config.threshold_bps)?;
        result_dict.set_item("exec_delay", cr.config.exec_delay)?;
        result_dict.set_item("block_signal_count", cr.block_signal_count)?;

        // Convert trades
        let trades_list = PyList::empty(py);
        for trade in &cr.trades {
            trades_list.append(trade.to_pydict(py))?;
        }
        result_dict.set_item("trades", trades_list)?;

        // Convert entry signals
        let signals_list = PyList::empty(py);
        for sig in &cr.entry_signals {
            signals_list.append(sig.to_pydict(py))?;
        }
        result_dict.set_item("entry_signals", signals_list)?;

        py_results.append(result_dict)?;
    }

    Ok(py_results)
}

#[pymodule]
fn twap_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compute_twap, m)?)?;
    m.add_function(wrap_pyfunction!(compute_twap_batch, m)?)?;
    m.add_function(wrap_pyfunction!(run_batch, m)?)?;
    Ok(())
}
