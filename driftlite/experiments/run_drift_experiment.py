import sys
import os
import pandas as pd
import numpy as np

# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from driftlite.data.data_loader import get_base_data, simulate_drift, split_baseline_and_deployment
from driftlite.model.model_trainer import ModelWrapper
from driftlite.monitor.drift_tests import DriftDetector
from driftlite.reports.generate_report import DriftReporter

def run_experiment():
    print("🚀 Starting Driftlite Experiment...")
    
    # 1. Load Data
    df = get_base_data(dataset_type='classification')
    baseline_df, deployment_df = split_baseline_and_deployment(df)
    
    # Split baseline into train and test for honest evaluation
    from sklearn.model_selection import train_test_split as holdout_split
    train_df, test_df = holdout_split(baseline_df, test_size=0.2, random_state=42)
    
    print(f"📊 Data loaded. Training size: {len(train_df)}, Baseline Test size: {len(test_df)}, Deployment batch size: {len(deployment_df)}")
    
    # 2. Train Model
    X_train = train_df.drop('target', axis=1)
    y_train = train_df['target']
    
    model = ModelWrapper(model_type='classification')
    model.fit(X_train, y_train)
    
    # Evaluate on held-out test set (Baseline Window)
    X_test = test_df.drop('target', axis=1)
    y_test = test_df['target']
    baseline_acc = model.evaluate(X_test, y_test)
    print(f"✅ Model trained. Baseline (Held-out) Accuracy: {baseline_acc:.4f}")
    
    # 3. Simulate Drift in Deployment
    # We'll simulate a severe distribution shift in 'mean radius'
    drifting_batch = simulate_drift(deployment_df, drift_type='distribution_shift', severity=1.5, feature='mean radius')
    print("⚠️ Simulated severe (x1.5) distribution shift in 'mean radius'.")
    
    # 4. Measure Performance on Drifted Data
    X_drift = drifting_batch.drop('target', axis=1)
    y_drift = drifting_batch['target']
    drifted_acc = model.evaluate(X_drift, y_drift)
    print(f"📉 Model Accuracy on Drifted Batch: {drifted_acc:.4f} (Drop: {baseline_acc - drifted_acc:.4f})")
    
    # 5. Detect Drift
    detector = DriftDetector()
    reporter = DriftReporter(output_dir='reports')
    
    features_to_check = ['mean radius', 'mean texture', 'mean perimeter']
    drift_results = {}
    plot_paths = {}
    
    # Generate performance impact plot
    perf_plot_path = os.path.join(reporter.artifacts_dir, "performance_impact.png")
    reporter.plot_performance_drop(baseline_acc, drifted_acc, save_path=perf_plot_path)
    plot_paths['Performance Impact'] = perf_plot_path
    
    for feat in features_to_check:
        res = detector.check_drift(baseline_df[feat], drifting_batch[feat])
        drift_results[feat] = res
        
        # Generate plot
        plot_path = os.path.join(reporter.artifacts_dir, f"{feat.replace(' ', '_')}_dist.png")
        reporter.plot_feature_distribution(baseline_df[feat], drifting_batch[feat], feat, save_path=plot_path)
        plot_paths[feat] = plot_path
        
        print(f"🔍 Feature '{feat}': PSI={res['psi']:.4f}, KS p-value={res['ks_p_value']:.4e}")
        
    # 6. Generate Overall Summary
    detected_features = [f for f, r in drift_results.items() if r['psi_drift'] or r['ks_drift']]
    summary = f"Analysis detected significant drift in {len(detected_features)} features: {', '.join(detected_features)}. "
    summary += f"Crucially, this drift correlates with a performance drop of {baseline_acc - drifted_acc:.4f} in accuracy, "
    summary += "demonstrating the impact of feature instability on model reliability."
    
    # 7. Final Report
    perf_metrics = {
        'baseline_accuracy': baseline_acc,
        'drifted_accuracy': drifted_acc
    }
    report_path = reporter.generate_markdown_report(drift_results, summary, plot_paths, performance_metrics=perf_metrics)
    print(f"📄 Professional Report generated at: {report_path}")

if __name__ == "__main__":
    run_experiment()
