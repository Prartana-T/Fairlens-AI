import pandas as pd
import numpy as np
from sklearn.utils import resample

def detect_sensitive_attributes(df):
    """Simple heuristic to suggest sensitive columns."""
    common_sensitive_names = ['gender', 'sex', 'race', 'ethnicity', 'age', 'religion', 'marital_status', 'disability']
    detected = []
    for col in df.columns:
        if col.lower() in common_sensitive_names:
            detected.append(col)
    return detected

def calculate_metrics(df, target_col, sensitive_col):
    """
    Calculates fairness metrics:
    - Demographic Parity Difference (DPD)
    - Disparate Impact Ratio (DIR)
    Assuming target_col = 1 is favorable outcome.
    """
    if target_col not in df.columns or sensitive_col not in df.columns:
        return None
        
    metrics = {}
    groups = df[sensitive_col].unique()
    
    if len(groups) < 2:
        return {"error": "Sensitive column must have at least 2 groups"}
        
    # Calculate positive outcome rate per group
    group_rates = {}
    for g in groups:
        group_df = df[df[sensitive_col] == g]
        if len(group_df) > 0:
            rate = group_df[target_col].mean()
            group_rates[g] = rate
        else:
            group_rates[g] = 0.0
            
    metrics['group_rates'] = group_rates
    
    # Identify max and min rates
    max_rate = max(group_rates.values())
    min_rate = min(group_rates.values())
    
    # Demographic Parity Difference (Difference between highest and lowest approval rates)
    metrics['demographic_parity_diff'] = max_rate - min_rate
    
    # Disparate Impact Ratio (Min Rate / Max Rate)
    # 1.0 is perfect fairness. < 0.8 is often considered disparate impact (four-fifths rule)
    if max_rate > 0:
        metrics['disparate_impact_ratio'] = min_rate / max_rate
    else:
        metrics['disparate_impact_ratio'] = 1.0
        
    return metrics

def mitigate_bias(df, target_col, sensitive_col, strategy="Drop Sensitive Feature"):
    """
    Applies a simple bias mitigation strategy.
    Strategies:
    - "Drop Sensitive Feature": Removes the sensitive column.
    - "Rebalancing (Undersampling)": Balances the dataset so all groups have equal representation.
    """
    df_mitigated = df.copy()
    
    if strategy == "Drop Sensitive Feature":
        if sensitive_col in df_mitigated.columns:
            df_mitigated = df_mitigated.drop(columns=[sensitive_col])
            
    elif strategy == "Rebalancing (Undersampling)":
        # Find the minimum group size
        min_size = df_mitigated[sensitive_col].value_counts().min()
        
        # Sample each group down to min_size
        dfs = []
        for g in df_mitigated[sensitive_col].unique():
            group_df = df_mitigated[df_mitigated[sensitive_col] == g]
            sampled_df = resample(group_df, replace=False, n_samples=min_size, random_state=42)
            dfs.append(sampled_df)
            
        df_mitigated = pd.concat(dfs).reset_index(drop=True)
        
    return df_mitigated
