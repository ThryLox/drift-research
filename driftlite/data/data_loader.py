import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split

def get_base_data(dataset_type='classification'):
    """
    Load a baseline dataset from sklearn.
    """
    if dataset_type == 'classification':
        data = load_breast_cancer()
    else:
        data = load_diabetes()
        
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    return df

def simulate_drift(df, drift_type='noise', severity=0.1, feature=None):
    """
    Simulate different types of drift on a dataframe.
    
    Args:
        df (DataFrame): The original data.
        drift_type (str): 'noise', 'distribution_shift', or 'label_noise'.
        severity (float): Scale of the drift.
        feature (str): Specific feature to apply drift to (if None, all features).
    """
    df_drifting = df.copy()
    features = [c for c in df.columns if c != 'target']
    
    if drift_type == 'noise':
        # Add Gaussian noise
        target_features = [feature] if feature else features
        for feat in target_features:
            std = df[feat].std()
            df_drifting[feat] += np.random.normal(0, std * severity, size=len(df))
            
    elif drift_type == 'distribution_shift':
        # Shift the mean of features
        target_features = [feature] if feature else features
        for feat in target_features:
            mean_shift = df[feat].mean() * severity
            df_drifting[feat] += mean_shift
            
    elif drift_type == 'label_noise':
        # Flip labels or add noise to targets
        if 'target' in df.columns:
            if df['target'].nunique() <= 2: # Classification
                mask = np.random.random(size=len(df)) < severity
                df_drifting.loc[mask, 'target'] = 1 - df_drifting.loc[mask, 'target']
            else: # Regression
                std = df['target'].std()
                df_drifting['target'] += np.random.normal(0, std * severity, size=len(df))
                
    return df_drifting

def split_baseline_and_deployment(df, train_size=0.5):
    """
    Split data into 'baseline' (training) and 'deployment' batches.
    """
    baseline, deployment = train_test_split(df, train_size=train_size, random_state=42)
    return baseline, deployment
