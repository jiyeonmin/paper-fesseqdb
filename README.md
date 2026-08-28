# FeS Cluster Predictor

Predicts the presence of Iron-Sulfur (FeS) clusters in protein sequences.
There are three ways to use it: the hosted web app, the same app run locally,
or the command line tool.

> **Note:** Please ensure your input is a **single-chain sequence** containing only the 20 standard amino acids.

> **Note:** Input must be **protein** sequences. A nucleotide genome does not fail loudly - the DNA letters are read as amino acids and the scores are meaningless.

**Reference:**
Min, J., Brooks, B.R. & Amin, M. [FeSseqdb: a curated sequence-level database and interpretable machine learning framework for identifying iron–sulfur proteins](https://link.springer.com/article/10.1186/s12859-026-06448-6). *BMC Bioinformatics* (2026).

## Web App

Nothing to install - open <https://paper-fesseqdb.streamlit.app/> and paste your
sequences into the text box, one per line. A single sequence also gets a SHAP
plot showing which features drove the prediction; multiple sequences get the
results table and a CSV download only.

## Web App, Run Locally

The same app on your own machine:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Command Line Tool

`fes_predict.py` runs the same model as the web app, on a whole file at once. It
gives the results table and CSV only, never a SHAP plot - so for SHAP, put that
one sequence into the web app.

```bash
# pip install -r requirements.txt                        # first time only
python fes_predict.py example_sequences.fasta            # print results
python fes_predict.py example_sequences.fasta -o out.csv # save as CSV
```

### Input

FASTA. One `>` header per protein; a sequence may span any number of lines:

```
>2FDN_1|Chain A|FERREDOXIN|Clostridium acidurici (1556)
AYVINEACISCGACEPECPVNAISSGDDRYVIDADTCIDCGACAGVCPVDAPVQA
```

Headers are optional. Without them **one line is one sequence** - the same input
the web app's text box takes.

[`example_sequences.fasta`](example_sequences.fasta) is included to try it on.

### Output

```
                                                Header  Length Prediction  Probability
2FDN_1|Chain A|FERREDOXIN|Clostridium acidurici (1556)      55   Positive       0.9900
4HHB_2|Chains B, D|Hemoglobin subunit beta|Homo sapiens     146   Negative       0.0000
```
