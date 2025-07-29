# Default Thresholds for Drift Detection

THRESHOLDS = {
    'psi': {
        'low': 0.1,    # Stable
        'medium': 0.2, # Warning
        'high': 0.3    # Drift detected
    },
    'ks': {
        'p_value': 0.05 # Standard significance level
    },
    'mean_shift': {
        'std_multiplier': 2.0 # Detect shifts > 2 standard deviations
    }
}

REPORT_CONFIG = {
    'visualize_top_n_features': 5,
    'style': 'seaborn-v0_8-muted',
    'output_dir': 'reports/artifacts'
}
