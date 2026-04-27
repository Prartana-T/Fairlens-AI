import pandas as pd
from bias import calculate_metrics, mitigate_bias
from model import train_and_evaluate
from gemini import get_bias_explanation

def run_full_audit(df, target_col, sensitive_col, mitigation_strategy="None", api_key=None):
    """
    Antigravity Workflow Pipeline:
    1. Detect Bias (Original Data)
    2. Evaluate Model (Original Data)
    3. Generate AI Explanation
    4. Apply Mitigation (If requested)
    5. Detect Bias (Mitigated Data)
    6. Evaluate Model (Mitigated Data)
    """
    results = {
        "original_metrics": None,
        "original_model_eval": None,
        "ai_explanation": None,
        "mitigated_metrics": None,
        "mitigated_model_eval": None,
        "mitigated_df": None,
        "status": "success"
    }
    
    try:
        # Step 1: Original Bias Metrics
        results["original_metrics"] = calculate_metrics(df, target_col, sensitive_col)
        
        # Step 2: Original Model Evaluation
        results["original_model_eval"] = train_and_evaluate(df, target_col)
        
        # Step 3: AI Explanation (only if API key provided and metrics calculated)
        if api_key and results["original_metrics"] and "error" not in results["original_metrics"]:
            from gemini import configure_gemini
            configure_gemini(api_key)
            results["ai_explanation"] = get_bias_explanation(
                results["original_metrics"], 
                sensitive_col, 
                target_col
            )
            
        # Step 4-6: Mitigation and Re-evaluation
        if mitigation_strategy and mitigation_strategy != "None":
            # Apply Mitigation
            mitigated_df = mitigate_bias(df, target_col, sensitive_col, strategy=mitigation_strategy)
            results["mitigated_df"] = mitigated_df
            
            # Re-calculate Bias Metrics
            results["mitigated_metrics"] = calculate_metrics(mitigated_df, target_col, sensitive_col)
            
            # Re-evaluate Model
            results["mitigated_model_eval"] = train_and_evaluate(mitigated_df, target_col)
            
    except Exception as e:
        results["status"] = f"Error: {str(e)}"
        
    return results
