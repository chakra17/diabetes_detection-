import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diabetes Risk (NHANES)", page_icon="🩺", layout="centered")
st.title("🩺 Diabetes Risk Predictor (NHANES)")

# Load artifacts
pipe = joblib.load("diabetes_rf_pipeline.joblib")
feature_cols = json.load(open("feature_list.json"))

st.markdown("Enter values below, then click **Predict**.")

# Simple inputs (matches your feature order)
defaults = {"RIDAGEYR":50,"RIAGENDR":1,"BMXBMI":28,"LBXGLU":100,"LBXGH":100,"BPXSY1":120,"BPXDI1":80,"BPXPULS":75,"PAD680":300}
cols = st.columns(3)
vals = {}
for i, col in enumerate(feature_cols):
    c = cols[i % 3]
    if col == "RIAGENDR":
        vals[col] = c.selectbox("RIAGENDR (1=Male, 2=Female)", [1, 2], index=0)
    else:
        vals[col] = c.number_input(col, value=float(defaults.get(col, 0.0)))

if st.button("Predict"):
    X_new = pd.DataFrame([[vals[c] for c in feature_cols]], columns=feature_cols)
    proba = pipe.predict_proba(X_new)[:, 1][0]
    pred = int(proba >= 0.5)

    st.subheader("Result")
    st.metric("Estimated diabetes probability", f"{proba:.3f}")
    st.write("Prediction:", "**Diabetes (1)**" if pred == 1 else "**No Diabetes (0)**")

st.caption("Educational demo — not medical advice.")
