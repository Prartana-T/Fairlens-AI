import streamlit as st
import pandas as pd
import json
import plotly.express as px

from bias import detect_sensitive_attributes
from pipeline import run_full_audit
from gemini import configure_gemini, chat_with_data
from generate_mock_data import create_mock_dataset
import os

st.set_page_config(page_title="FairLens AI+", page_icon="⚖️", layout="wide")

# Initialize session state for chatbot
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "df" not in st.session_state:
    st.session_state.df = None
if "audit_results" not in st.session_state:
    st.session_state.audit_results = None

# Sidebar
st.sidebar.title("FairLens AI+ ⚖️")
st.sidebar.markdown("Ensure fairness and detect bias in automated decision systems.")

api_key = st.sidebar.text_input("Gemini API Key", type="password", help="Required for AI Explanations and Chatbot")

st.sidebar.subheader("1. Data Input")
uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])
use_mock_data = st.sidebar.button("Or Use Mock Data")

if use_mock_data:
    if not os.path.exists("mock_dataset.csv"):
        create_mock_dataset("mock_dataset.csv")
    st.session_state.df = pd.read_csv("mock_dataset.csv")
    st.sidebar.success("Loaded Mock Dataset!")

elif uploaded_file is not None:
    st.session_state.df = pd.read_csv(uploaded_file)
    st.sidebar.success("File uploaded successfully!")

if st.session_state.df is not None:
    df = st.session_state.df
    
    st.sidebar.subheader("2. Configuration")
    target_col = st.sidebar.selectbox("Select Target Column (Outcome)", options=df.columns, index=len(df.columns)-1)
    
    suggested_sensitive = detect_sensitive_attributes(df)
    default_idx = df.columns.get_loc(suggested_sensitive[0]) if suggested_sensitive else 0
    sensitive_col = st.sidebar.selectbox("Select Sensitive Attribute", options=df.columns, index=int(default_idx))
    
    st.sidebar.subheader("3. Mitigation Strategy")
    mitigation_strategy = st.sidebar.selectbox("Choose Strategy", 
                                               ["None", "Drop Sensitive Feature", "Rebalancing (Undersampling)"])
                                               
    if st.sidebar.button("Run Full Audit Workflow"):
        with st.spinner("Running Antigravity Bias Pipeline..."):
            st.session_state.audit_results = run_full_audit(
                df, 
                target_col, 
                sensitive_col, 
                mitigation_strategy, 
                api_key
            )
            
# Main Panel
st.title("FairLens AI+ Dashboard")

if st.session_state.df is None:
    st.info("👈 Please upload a dataset or use the mock data to begin.")
else:
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Data Preview", "Bias Analysis", "AI Insights", "Mitigation Impact", "Chatbot"])
    
    with tab1:
        st.header("Dataset Overview")
        st.dataframe(st.session_state.df.head(100))
        
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"Total Rows: {len(st.session_state.df)}")
            st.write(f"Total Columns: {len(st.session_state.df.columns)}")
        with col2:
            st.write("Target Distribution:")
            target_counts = st.session_state.df[target_col].value_counts().reset_index()
            target_counts.columns = [target_col, 'count']
            fig = px.pie(target_counts, values='count', names=target_col, hole=0.4)
            st.plotly_chart(fig, use_container_width=True)

    if st.session_state.audit_results:
        res = st.session_state.audit_results
        
        if res["status"] != "success":
            st.error(res["status"])
        else:
            with tab2:
                st.header("Bias Metrics Analysis")
                orig_metrics = res["original_metrics"]
                
                if orig_metrics and "error" not in orig_metrics:
                    col1, col2 = st.columns(2)
                    col1.metric("Demographic Parity Difference", f"{orig_metrics['demographic_parity_diff']:.3f}", help="Ideal is 0.0")
                    col2.metric("Disparate Impact Ratio", f"{orig_metrics['disparate_impact_ratio']:.3f}", help="Ideal is 1.0. <0.8 is problematic.")
                    
                    st.subheader("Approval Rates by Group")
                    rates_df = pd.DataFrame(list(orig_metrics['group_rates'].items()), columns=['Group', 'Approval Rate'])
                    fig = px.bar(rates_df, x='Group', y='Approval Rate', color='Group', text_auto='.2f', title=f"Approval Rate by {sensitive_col}")
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.subheader("Model Performance (Original Data)")
                    if res["original_model_eval"]:
                        col3, col4 = st.columns(2)
                        col3.metric("Accuracy", f"{res['original_model_eval'].get('accuracy', 0):.2%}")
                        col4.metric("F1 Score", f"{res['original_model_eval'].get('f1_score', 0):.2%}")
                else:
                    st.warning("Could not calculate metrics. Check target/sensitive columns.")
                    
            with tab3:
                st.header("AI Insights & Explanation")
                if res["ai_explanation"]:
                    st.markdown(res["ai_explanation"])
                elif not api_key:
                    st.warning("Please provide a Gemini API Key in the sidebar to generate AI insights.")
                else:
                    st.error("Failed to generate AI explanation.")
                    
            with tab4:
                st.header("Mitigation Impact")
                if mitigation_strategy == "None":
                    st.info("No mitigation strategy was selected.")
                else:
                    st.write(f"Applied Strategy: **{mitigation_strategy}**")
                    
                    col1, col2 = st.columns(2)
                    
                    # Original vs Mitigated Metrics
                    orig = res["original_metrics"]
                    mit = res["mitigated_metrics"]
                    
                    if orig and mit and "error" not in orig and "error" not in mit:
                        with col1:
                            st.subheader("Before Mitigation")
                            st.metric("Demographic Parity Diff", f"{orig['demographic_parity_diff']:.3f}")
                            st.metric("Disparate Impact Ratio", f"{orig['disparate_impact_ratio']:.3f}")
                            
                        with col2:
                            st.subheader("After Mitigation")
                            st.metric("Demographic Parity Diff", f"{mit['demographic_parity_diff']:.3f}", 
                                      delta=f"{mit['demographic_parity_diff'] - orig['demographic_parity_diff']:.3f}", delta_color="inverse")
                            st.metric("Disparate Impact Ratio", f"{mit['disparate_impact_ratio']:.3f}", 
                                      delta=f"{mit['disparate_impact_ratio'] - orig['disparate_impact_ratio']:.3f}", delta_color="normal")
                                      
                        st.subheader("Model Performance Trade-off")
                        orig_eval = res["original_model_eval"]
                        mit_eval = res["mitigated_model_eval"]
                        
                        m1, m2 = st.columns(2)
                        m1.metric("Original Accuracy", f"{orig_eval.get('accuracy', 0):.2%}")
                        m2.metric("Mitigated Accuracy", f"{mit_eval.get('accuracy', 0):.2%}", 
                                  delta=f"{mit_eval.get('accuracy', 0) - orig_eval.get('accuracy', 0):.2%}")
                    
            with tab5:
                st.header("Chat with Data (FairLens Assistant)")
                if not api_key:
                    st.warning("Please provide a Gemini API Key in the sidebar to use the chatbot.")
                else:
                    # Display chat history
                    for msg in st.session_state.chat_history:
                        with st.chat_message(msg["role"]):
                            st.markdown(msg["content"])
                            
                    # Chat input
                    if prompt := st.chat_input("Ask a question about the bias in this dataset..."):
                        # Append user msg
                        st.session_state.chat_history.append({"role": "user", "content": prompt})
                        with st.chat_message("user"):
                            st.markdown(prompt)
                            
                        # Generate response
                        with st.chat_message("assistant"):
                            with st.spinner("Thinking..."):
                                configure_gemini(api_key)
                                
                                df_summary = st.session_state.df.describe(include='all').to_string()
                                metrics_summary = json.dumps(res["original_metrics"], indent=2)
                                
                                response_text = chat_with_data(
                                    st.session_state.chat_history, 
                                    prompt, 
                                    df_summary, 
                                    metrics_summary
                                )
                                st.markdown(response_text)
                        
                        # Append assistant msg
                        st.session_state.chat_history.append({"role": "assistant", "content": response_text})
