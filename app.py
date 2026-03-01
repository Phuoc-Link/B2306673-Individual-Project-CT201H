import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
from scipy.sparse import hstack
import plotly.express as px

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="SQL Injection Detection", layout="wide")

# --- FEATURE EXTRACTION HELPER FUNCTION ---
def extract_features(query):
    features = {}
    features['no_single_qts'] = query.count("'")
    features['no_double_qts'] = query.count('"')
    features['no_punct'] = len(re.findall(r'[.,:;?!=/-]', query))
    features['no_single_cmnt'] = query.count("--")
    features['no_mult_cmnt'] = query.count("/*")
    features['no_space'] = query.count(" ")
    features['no_perc'] = query.count("%")
    features['no_log_opt'] = len(re.findall(r'(OR|AND|NOT|XOR)', query, re.IGNORECASE))
    features['no_arith'] = len(re.findall(r'[+\-*/%]', query))
    features['no_null'] = query.lower().count("null")
    features['no_hexa'] = len(re.findall(r'0x[0-9a-fA-F]+', query))
    features['no_alpha'] = sum(c.isalpha() for c in query)
    features['no_digit'] = sum(c.isdigit() for c in query)
    
    # Keyword features
    chr_char_null = len(re.findall(r'(chr|char|null)', query, re.IGNORECASE))
    features['len_of_chr_char_null'] = chr_char_null
    
    # Common SQL Keywords count
    sql_keywords = ['select', 'update', 'insert', 'delete', 'drop', 'union', 'where']
    features['genuine_keywords'] = sum(query.lower().count(k) for k in sql_keywords)
    
    return features

# --- LOAD MODELS & TRANSFORMERS ---
@st.cache_resource
def load_assets():
    # Load the XGBoost model
    model = joblib.load('saved_model_tfidf_unigram_xgb.pkl')
    # Load the TF-IDF Vectorizer
    vectorizer = joblib.load('tfidf_vectorizer.pkl') 
    # Load the Scaler
    scaler = joblib.load('scaler.pkl') 
    return model, vectorizer, scaler

# --- USER INTERFACE ---
st.title("🛡️ SQL Injection Detection System")
st.markdown("This system detects SQL Injection attacks using **XGBoost** and **TF-IDF Unigram** features.")

query_input = st.text_area("Enter SQL Query to analyze:", placeholder="Example: SELECT * FROM users WHERE id = 1 OR 1=1 --")

if st.button("Check Query"):
    if query_input.strip() == "":
        st.warning("Please enter a query to analyze.")
    else:
        try:
            model, vectorizer, scaler = load_assets()

            # 1. Transform Text using TF-IDF
            text_tfidf = vectorizer.transform([query_input])

            # 2. Extract Numerical Features
            num_feats = extract_features(query_input)
            num_df = pd.DataFrame([num_feats])
            
            # Column order must match the training phase exactly
            ordered_cols = ['no_single_qts', 'no_double_qts', 'no_punct', 'no_single_cmnt', 
                            'no_mult_cmnt', 'no_space', 'no_perc', 'no_log_opt', 'no_arith', 
                            'no_null', 'no_hexa', 'no_alpha', 'no_digit', 
                            'len_of_chr_char_null', 'genuine_keywords']
            
            num_values = num_df[ordered_cols].values
            
            # 3. Apply Scaling
            num_scaled = scaler.transform(num_values) 

            # 4. Combine Features (hstack)
            final_input = hstack((text_tfidf, num_scaled)).tocsr()

            # 5. Prediction
            prediction = model.predict(final_input)[0]
            probability = model.predict_proba(final_input)[0][1]

            # --- DISPLAY RESULTS & VISUALIZATION ---
            st.divider()
            col1, col2 = st.columns([1, 2])

            with col1:
                if prediction == 1:
                    # Make the alert box smaller using custom HTML/CSS
                    st.markdown(
                        """
                        <div style="background-color: #ffebee; padding: 10px; border-radius: 10px; border: 1px solid #ffcdd2; text-align: center;">
                            <h3 style="color: #b71c1c; margin: 0; font-size: 20px; ">🚨 ATTACK DETECTED!</h3>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                    st.metric("Threat Level", f"{probability*100:.2f}%")
                else:
                    st.markdown(
                        """
                        <div style="background-color: #e8f5e9; padding: 10px; border-radius: 10px; border: 1px solid #c8e6c9; text-align: center;">
                            <h3 style="color: #1b5e20; margin: 0; font-size: 20px;">✅ QUERY IS SAFE</h3>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                    st.metric("Safety Score", f"{(1-probability)*100:.2f}%")
            
            with col2:
                # Visualize the most important extracted features
                viz_data = pd.DataFrame({
                    'Feature': list(num_feats.keys()),
                    'Count': list(num_feats.values())
                }).sort_values(by='Count', ascending=False)
                
                # Only display features with values > 0 for a cleaner chart
                viz_data = viz_data[viz_data['Count'] > 0]
            
                if not viz_data.empty:
                    fig = px.bar(
                        viz_data, 
                        x='Count', 
                        y='Feature', 
                        orientation='h',
                        title="<b>SUSPICIOUS PATTERN ANALYSIS</b>",
                        color='Count',
                        color_continuous_scale='Reds',
                        text='Count'
                    )

                    fig.update_traces(
                        texttemplate='<b>%{text}</b>', 
                        textposition='outside',
                        textfont=dict(
                            size=17,          
                            color='black'     
                        ),
                        marker_line_color='rgb(120, 0, 0)',
                        marker_line_width=2,
                        opacity=1.0
                    )

                    fig.update_layout(

                        title=dict(
                            text="<b>SUSPICIOUS PATTERN ANALYSIS</b>",
                            x=0.5,
                            xanchor='center',
                            font=dict(size=24)
                        ),

                        xaxis=dict(
                            title=dict(
                                text="<b>Number of Occurrences</b>",
                                font=dict(size=20)
                            ),
                            tickfont=dict(
                                size=17,
                                color='black'
                            )
                        ),

                        yaxis=dict(
                            title=dict(
                                text="<b>Technical Features</b>",
                                font=dict(size=20)
                            ),
                            tickfont=dict(
                                size=17,
                                color='black'
                            )
                        ),

                        coloraxis_colorbar=dict(
                            title=dict(
                                text="<b>Count</b>",
                                font=dict(size=20)   
                            ),
                            tickfont=dict(
                                size=17,            
                                color='black'
                            )
                        ),

                        showlegend=False,
                        height=500,
                        plot_bgcolor='#f8f9fa',
                        paper_bgcolor='white',
                        margin=dict(l=120, r=50, t=90, b=60),  
                    )
                                    
                    # Add a border container around the chart to make it stand out
                    st.container(border=True).plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No suspicious patterns found.")

            # Display detailed table below (Optional)
            with st.expander("View Technical Feature Details"):
                st.table(num_df)
                
        except FileNotFoundError:
            st.error("Error: Model, Vectorizer, or Scaler file not found. Ensure .pkl files are in the correct directory.")
        except Exception as e:
            st.error(f"An error occurred: {e}")

st.sidebar.info("Model: XGBoost Classifier\nFeatures: TF-IDF Unigram + Numerical Features")
