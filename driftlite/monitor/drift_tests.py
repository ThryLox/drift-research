from .statistics import calculate_psi, calculate_ks_stat

class DriftDetector:
    def __init__(self, psi_threshold=0.1, ks_threshold=0.05):
        """
        Initialize the drift detector with configurable thresholds.
        
        Args:
            psi_threshold (float): Threshold for PSI. Typical values:
                                   < 0.1: No significant change.
                                   0.1 - 0.2: Moderate change.
                                   > 0.2: Significant change.
            ks_threshold (float): p-value threshold for KS test (typically 0.05).
        """
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold

    def check_drift(self, baseline, current):
        """
        Check for drift using PSI and KS tests.
        """
        psi = calculate_psi(baseline, current)
        ks_stat, p_value = calculate_ks_stat(baseline, current)
        
        results = {
            'psi': psi,
            'psi_drift': psi > self.psi_threshold,
            'ks_stat': ks_stat,
            'ks_p_value': p_value,
            'ks_drift': p_value < self.ks_threshold
        }
        
        return results

    def get_summary(self, results):
        """
        Generate a human-readable summary of the drift results.
        """
        summary = []
        if results['psi_drift']:
            summary.append(f"PSI ({results['psi']:.4f}) indicates significant distribution shift.")
        else:
            summary.append(f"PSI ({results['psi']:.4f}) shows stability.")
            
        if results['ks_drift']:
            summary.append(f"KS-Test (p-value={results['ks_p_value']:.4f}) detects a change in the distribution.")
        else:
            summary.append(f"KS-Test (p-value={results['ks_p_value']:.4f}) confirms no significant change.")
            
        return " ".join(summary)
