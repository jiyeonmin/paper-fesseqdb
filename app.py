import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

TRAINING_COLUMNS = [
    'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y', 'min_dist', 'avg_dist', 'Length'
]

@st.cache_resource
def load_artifacts():
    model = joblib.load('rf_model.pkl')
    scaler = joblib.load('robust_scaler.pkl')
    return model, scaler

def extract_features(seq):
    seq = seq.strip().upper()
    if not seq:
        return None
        
    features = {aa: seq.count(aa) for aa in "ACDEFGHIKLMNPQRSTVWY"}
    
    cys_idx = [i for i, aa in enumerate(seq) if aa == 'C']
    dists = []
    for i in range(len(cys_idx)):
        for j in range(i + 1, len(cys_idx)):
            dists.append(cys_idx[j] - cys_idx[i])
            
    features['min_dist'] = np.min(dists) if dists else 0.0
    features['avg_dist'] = np.mean(dists) if dists else 0.0
    features['Length'] = len(seq)
    
    return features

def main():
    st.set_page_config(page_title="FeS Predictor", page_icon="🎯")
    
    st.title("FeS Cluster Predictor")

    st.markdown(
        "**Paper:** [FeSseqdb: a curated sequence-level database and interpretable machine learning framework for identifying iron–sulfur proteins](https://link.springer.com/article/10.1186/s12859-026-06448-6), *BMC Bioinformatics* (2026)."
    )

    st.write("This tool predicts the presence of Iron-Sulfur (FeS) clusters in protein sequences based on amino acid composition and cysteine spacing. For a single sequence input, " \
    "it provides Explainable AI (SHAP) to provide feature-level insights into how key sequence features drive the prediction (batch inputs will output a summary table and CSV download only). " \
    "For more details, please refer to the original paper.")
    st.markdown("**Model Performance:** Random Forest with SVMSMOTE & Robust scaling (AUC: 0.99, F1-Score: 0.90, Precision: 0.95)")

    model, scaler = load_artifacts()

    st.warning("""
    ⚠️ **Important Notice:**
    * **Single-Chain Input:** Please ensure your input is a **single-chain** protein sequence. Submitting multi-chain complexes may result in inaccurate predictions.
    * **Standard Amino Acids Only:** This model was trained on the **20 standard amino acids**. Entering non-standard characters (e.g., X, U) may lead to unreliable or incorrect results.
    """)

    st.write("💡 *Tip: You can enter multiple sequences (one per line) for batch processing.*")
    seq_input = st.text_area("Enter protein sequence(s) (FASTA format without header):", height=200, placeholder="MASWSHAPKF...\nCASYKVTLKTP...")
    

    if st.button("Predict"):
        if not seq_input:
            st.warning("Please enter at least one sequence.")
            return
            
        raw_lines = seq_input.split('\n')
        sequences = [line.strip().upper() for line in raw_lines if line.strip()]
        
        if not sequences:
            st.warning("Please enter valid sequences.")
            return

        # -----------------------------------------------------------------
        # CASE 1
        # -----------------------------------------------------------------
        if len(sequences) > 1:
            try:
                with st.spinner(f'Processing {len(sequences)} sequences...'):
                    results_list = []
                    features_list = []
                    
                    for idx, seq in enumerate(sequences):
                        feats = extract_features(seq)
                        if feats is None:
                            continue
                        
                        df_raw = pd.DataFrame([feats])[TRAINING_COLUMNS]
                        X_scaled = scaler.transform(df_raw)
                        
                        pred = model.predict(X_scaled)[0]
                        prob = model.predict_proba(X_scaled)[0][1]
                        
                        results_list.append({
                            "ID": f"Sequence_{idx+1}",
                            "Sequence": seq[:30] + "..." if len(seq) > 30 else seq, 
                            "Prediction": "Positive" if pred == 1 else "Negative",
                            "Probability": f"{prob:.1%}"
                        })
                    
                    df_results = pd.DataFrame(results_list)
                    
                st.subheader("Batch Prediction Results")
                st.dataframe(df_results, width='stretch')
                
                csv_data = df_results.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="✅ Download Results as CSV",
                    data=csv_data,
                    file_name="FeSseqdb_prediction_results.csv",
                    mime="text/csv",
                )
                
            except Exception as e:
                st.error(f"An error occurred during batch processing: {str(e)}")

        # -----------------------------------------------------------------
        # CASE 2
        # -----------------------------------------------------------------
        else:
            try:
                seq = sequences[0]
                with st.spinner('Analyzing sequence and generating explanation...'):
                    X_raw = extract_features(seq)
                    df_raw = pd.DataFrame([X_raw])[TRAINING_COLUMNS]
                    X_scaled = scaler.transform(df_raw)
                    
                    pred = model.predict(X_scaled)[0]
                    prob = model.predict_proba(X_scaled)[0][1]
                    
                col1, col2 = st.columns([2, 3])
                
                with col1:
                    st.subheader("Prediction Result")
                    if pred == 1:
                        st.success(f"**Positive** - FeS cluster detected\n\n(Probability: **{prob:.1%}**)")
                    else:
                        st.info(f"**Negative** - No FeS cluster detected\n\n(Probability: **{prob:.1%}**)")
                        
                    with st.expander("View extracted raw features"):
                        st.dataframe(df_raw.T.rename(columns={0: "Value"}), height=300)
                
                with col2:
                    st.subheader("Model Explanation (SHAP)")
                    # st.write("This waterfall plot shows how each sequence feature contributed to the final prediction probability.")
                    
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer(X_scaled)
                    
                    if len(shap_values.shape) == 3:
                        shap_explanation = shap_values[0, :, 1]
                    else:
                        shap_explanation = shap_values[0]
                    
                    shap_explanation.data = df_raw.iloc[0].values
                    shap_explanation.feature_names = TRAINING_COLUMNS
                    
                    fig, ax = plt.subplots(figsize=(6, 5))
                    shap.plots.waterfall(shap_explanation, show=False, max_display=10)
                    st.pyplot(fig, bbox_inches='tight')
                    plt.clf() 
                    
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")

    st.divider()
    st.markdown(
        "<div style='text-align: center; color: gray;'>"
        "<b>Developed by Jiyeon Min</b><br>"
        "<a href='mailto:jiyeonmin7@gmail.com' target='_blank'>Email</a> | "
        "<a href='https://linkedin.com/in/jiyeon-min' target='_blank'>LinkedIn</a>"
        "</div>", 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()