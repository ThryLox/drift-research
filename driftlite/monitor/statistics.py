import numpy as np
from scipy import stats

def calculate_psi(expected, actual, bins=10):
    """
    Calculate the Population Stability Index (PSI) between two distributions.
    
    Args:
        expected (array-like): Baseline distribution.
        actual (array-like): Comparative distribution.
        bins (int): Number of bins to use for discretization.
        
    Returns:
        float: PSI value.
    """
    def scale_range(input_array, min_val, max_val):
        input_array += -(np.min(input_array))
        input_array /= np.max(input_array) / (max_val - min_val)
        input_array += min_val
        return input_array

    breakpoints = np.arange(0, bins + 1) / bins * 100
    
    # Calculate the percentiles based on the expected distribution
    expected_percents = np.percentile(expected, breakpoints)
    
    # Bucket the expected and actual distributions
    expected_buckets = np.histogram(expected, bins=expected_percents)[0]
    actual_buckets = np.histogram(actual, bins=expected_percents)[0]
    
    # Add small epsilon to avoid division by zero
    expected_buckets = np.clip(expected_buckets, 1e-6, None)
    actual_buckets = np.clip(actual_buckets, 1e-6, None)
    
    expected_ratio = expected_buckets / len(expected)
    actual_ratio = actual_buckets / len(actual)
    
    # PSI Formula: sum((Actual% - Expected%) * ln(Actual% / Expected%))
    psi_values = (actual_ratio - expected_ratio) * np.log(actual_ratio / expected_ratio)
    psi_total = np.sum(psi_values)
    
    return psi_total

def calculate_ks_stat(sample1, sample2):
    """
    Calculate the Kolmogorov-Smirnov statistic and p-value.
    
    Args:
        sample1 (array-like): Baseline sample.
        sample2 (array-like): Comparative sample.
        
    Returns:
        tuple: (ks_statistic, p_value)
    """
    return stats.ks_2samp(sample1, sample2)

def calculate_basic_stats(data):
    """
    Calculate basic descriptive statistics.
    """
    return {
        'mean': np.mean(data),
        'std': np.std(data),
        'median': np.median(data),
        'min': np.min(data),
        'max': np.max(data)
    }
