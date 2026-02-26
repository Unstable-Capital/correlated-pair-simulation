use std::collections::VecDeque;

/// Quantization parameters for the Fenwick tree.
/// Ratios are filtered to [0.9, 1.1] in Python. We use a wider range for safety.
const RATIO_MIN: f64 = 0.80;
const SCALE: f64 = 1e7;
const BIT_SIZE: usize = 4_000_001; // covers ratios 0.80 to 1.20

/// Quantize a ratio to a Fenwick tree key.
#[inline]
fn quantize(ratio: f64) -> usize {
    let key = ((ratio - RATIO_MIN) * SCALE) as i64;
    key.clamp(0, (BIT_SIZE - 1) as i64) as usize
}

/// Fenwick tree (Binary Indexed Tree) supporting:
/// - count queries (how many values <= key)
/// - sum queries (sum of values <= key)
/// Used for O(log N) percentile-trimmed rolling mean.
struct FenwickTree {
    count: Vec<i64>,
    sum: Vec<f64>,
    size: usize,
    total_count: i64,
    total_sum: f64,
}

impl FenwickTree {
    fn new() -> Self {
        Self {
            count: vec![0i64; BIT_SIZE + 1],
            sum: vec![0.0f64; BIT_SIZE + 1],
            size: BIT_SIZE,
            total_count: 0,
            total_sum: 0.0,
        }
    }

    #[inline]
    fn update(&mut self, key: usize, count_delta: i64, sum_delta: f64) {
        self.total_count += count_delta;
        self.total_sum += sum_delta;
        let mut i = key + 1; // BIT is 1-indexed
        while i <= self.size {
            self.count[i] += count_delta;
            self.sum[i] += sum_delta;
            i += i & i.wrapping_neg();
        }
    }

    /// Prefix count: number of values with key <= k
    #[inline]
    fn prefix_count(&self, k: usize) -> i64 {
        let mut s = 0i64;
        let mut i = k + 1; // 1-indexed
        while i > 0 {
            s += self.count[i];
            i -= i & i.wrapping_neg();
        }
        s
    }

    /// Prefix sum: sum of ratio values with key <= k
    #[inline]
    fn prefix_sum(&self, k: usize) -> f64 {
        let mut s = 0.0f64;
        let mut i = k + 1; // 1-indexed
        while i > 0 {
            s += self.sum[i];
            i -= i & i.wrapping_neg();
        }
        s
    }

    /// Find the smallest key k such that prefix_count(k) >= target.
    /// Uses binary lifting for O(log N) search.
    fn find_by_count(&self, target: i64) -> usize {
        let mut pos = 0usize;
        let mut bit_mask = 1usize << 21; // >= log2(BIT_SIZE)
        let mut cumulative = 0i64;

        while bit_mask > 0 {
            let next = pos + bit_mask;
            if next <= self.size && cumulative + self.count[next] < target {
                cumulative += self.count[next];
                pos = next;
            }
            bit_mask >>= 1;
        }
        // pos is now the largest index with prefix_count < target
        // pos+1 (0-indexed: pos) is the answer, but since BIT is 1-indexed:
        pos // This is the 0-indexed key
    }

    /// Compute the percentile-trimmed mean.
    /// Trims values below p1 (1st percentile) and above p99 (99th percentile).
    fn trimmed_mean(&self) -> f64 {
        if self.total_count < 10 {
            // Not enough data points, return simple mean
            if self.total_count > 0 {
                return self.total_sum / self.total_count as f64;
            }
            return f64::NAN;
        }

        let n = self.total_count;

        // Find p1 key: smallest key where cumulative count >= 1% of total
        let p1_target = (n as f64 * 0.01).ceil() as i64;
        let p1_key = self.find_by_count(p1_target);

        // Find p99 key: smallest key where cumulative count >= 99% of total
        let p99_target = (n as f64 * 0.99).ceil() as i64;
        let p99_key = self.find_by_count(p99_target);

        // Sum and count for values in [p1_key, p99_key]
        let count_below_p1 = if p1_key > 0 {
            self.prefix_count(p1_key - 1)
        } else {
            0
        };
        let sum_below_p1 = if p1_key > 0 {
            self.prefix_sum(p1_key - 1)
        } else {
            0.0
        };

        let count_up_to_p99 = self.prefix_count(p99_key);
        let sum_up_to_p99 = self.prefix_sum(p99_key);

        let trimmed_count = count_up_to_p99 - count_below_p1;
        let trimmed_sum = sum_up_to_p99 - sum_below_p1;

        if trimmed_count > 0 {
            trimmed_sum / trimmed_count as f64
        } else {
            // Fallback: all values are outliers (shouldn't happen with reasonable data)
            self.total_sum / self.total_count as f64
        }
    }
}

/// Compute rolling TWAP with 1st/99th percentile outlier removal.
///
/// No downsampling — computes exact TWAP at every block position.
///
/// Args:
///     ratios: forward-filled ratio values for every block
///     window_blocks: number of blocks in the rolling window
///
/// Returns:
///     Vec<f64> with TWAP values (NaN for first window_blocks positions)
pub fn compute_twap_array(ratios: &[f64], window_blocks: usize) -> Vec<f64> {
    let n = ratios.len();
    let mut result = vec![f64::NAN; n];
    let mut tree = FenwickTree::new();
    let mut window: VecDeque<(usize, f64)> = VecDeque::with_capacity(window_blocks + 1);

    for i in 0..n {
        let ratio = ratios[i];

        // Skip NaN/Inf ratios to avoid corrupting the Fenwick tree
        if !ratio.is_finite() {
            continue;
        }

        let key = quantize(ratio);

        // Add new element
        tree.update(key, 1, ratio);
        window.push_back((key, ratio));

        // Evict oldest if window is full
        if window.len() > window_blocks {
            let (old_key, old_ratio) = window.pop_front().unwrap();
            tree.update(old_key, -1, -old_ratio);
        }

        // Compute TWAP once we have a full window (W values at indices 0..W-1).
        if i >= window_blocks - 1 {
            result[i] = tree.trimmed_mean();
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantize_roundtrip() {
        let ratio = 1.0;
        let key = quantize(ratio);
        // Key should map to the correct bucket
        let expected_key = ((ratio - RATIO_MIN) * SCALE) as usize;
        assert_eq!(key, expected_key);
    }

    #[test]
    fn test_simple_twap() {
        // Constant ratios should give that constant as TWAP
        let ratios = vec![1.0; 100];
        let result = compute_twap_array(&ratios, 10);
        assert!(result[8].is_nan()); // before window is full
        assert!((result[9] - 1.0).abs() < 1e-5); // first valid at index window_blocks-1
        assert!((result[99] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_twap_with_outliers() {
        // 98 values at 1.0, 1 outlier low, 1 outlier high = 100 total
        let mut ratios = vec![1.0; 98];
        ratios.push(0.9); // outlier low
        ratios.push(1.1); // outlier high
        let result = compute_twap_array(&ratios, 100);
        // First valid at index 99 (window_blocks - 1). Trimmed mean close to 1.0
        assert!((result[99] - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_sliding_window() {
        // First 10 values = 1.0, next 10 = 1.001
        let mut ratios = vec![1.0; 10];
        ratios.extend(vec![1.001; 10]);
        let result = compute_twap_array(&ratios, 10);
        // First valid at index 9: mean of [1.0; 10] = 1.0
        assert!((result[9] - 1.0).abs() < 1e-5);
        // At position 19: window is all 1.001
        assert!((result[19] - 1.001).abs() < 1e-4);
    }

    #[test]
    fn test_nan_input() {
        // NaN values should be skipped without corrupting the tree
        let mut ratios = vec![1.0; 50];
        ratios[25] = f64::NAN;
        let result = compute_twap_array(&ratios, 10);
        // Should still produce valid TWAP (NaN block skipped)
        assert!(result[49].is_finite());
    }
}
