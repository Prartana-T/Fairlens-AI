import google.generativeai as genai
import pandas as pd
import json

def configure_gemini(api_key):
    """Configures the Gemini API."""
    if api_key:
        genai.configure(api_key=api_key)
        return True
    return False

def get_bias_explanation(metrics, sensitive_col, target_col):
    """
    Generates a structured explanation of the bias metrics using Gemini.
    """
    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        prompt = f"""
        You are an AI fairness expert. Analyze the following bias metrics for a machine learning dataset.
        
        Context:
        - Target Column (Outcome): {target_col}
        - Sensitive Column: {sensitive_col}
        
        Metrics:
        {json.dumps(metrics, indent=2)}
        
        Please provide a response with the following sections using Markdown:
        1. **Summary of Bias**: A simple explanation (1-2 sentences) of what these numbers mean.
        2. **Root Cause Analysis**: Potential real-world reasons why this bias might exist in this context.
        3. **Recommendations**: 2-3 actionable steps to mitigate this bias.
        """
        
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error generating explanation: {str(e)}"

def chat_with_data(chat_history, user_message, df_summary, metrics_summary):
    """
    Handles conversational interactions about the dataset and bias.
    """
    try:
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        # Build system context
        context = f"""
        You are FairLens AI+, an assistant helping users understand fairness and bias in their dataset.
        
        Dataset Summary:
        {df_summary}
        
        Current Bias Metrics:
        {metrics_summary}
        
        Answer the user's question concisely and accurately based on the provided context.
        """
        
        # Convert Streamlit chat history format to Gemini format
        formatted_history = []
        for msg in chat_history:
            role = "user" if msg["role"] == "user" else "model"
            formatted_history.append({"role": role, "parts": [msg["content"]]})
            
        # Start chat with history
        chat = model.start_chat(history=formatted_history)
        
        # Add context to the latest message implicitly (or as a separate first message if history is empty)
        if not formatted_history:
            full_message = f"System Context:\n{context}\n\nUser Question:\n{user_message}"
        else:
             # Just pass the user message, assuming context was established or injecting it
             full_message = f"[Internal Context Reminder: Use the previously provided dataset info]\n\n{user_message}"
             # Actually, the Gemini API is stateless for context unless we pass it every time or put it in the first message.
             # Let's just prepend a brief reminder of the context.
             full_message = f"{context}\n\nUser Question:\n{user_message}"
             
        response = chat.send_message(full_message)
        return response.text
    except Exception as e:
        return f"Error in chat: {str(e)}"
