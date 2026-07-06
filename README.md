# FeS Cluster Predictor

A Streamlit web application to predict the presence of Iron-Sulfur (FeS) clusters in protein sequences.
Try the predictor here: https://paper-fesseqdb.streamlit.app/

> **Note:** Please ensure your input is a **single-chain sequence** containing only the 20 standard amino acids.

**Reference:**
Min, J., Brooks, B.R. & Amin, M. [FeSseqdb: a curated sequence-level database and interpretable machine learning framework for identifying iron–sulfur proteins](https://link.springer.com/article/10.1186/s12859-026-06448-6). *BMC Bioinformatics* (2026).

## Running Locally
To run this app on your local machine:

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
