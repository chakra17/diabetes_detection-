import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diabetes Risk (NHANES)", page_icon="🩺", layout="centered")

# --- Load model + features ---
# If your model is named diabetes_rf_pipeline.joblib, change the line below accordingly.
MODEL_FILE = "diabetes_rf_pipeline.joblib"   # or "diabetes_best_pipeline.joblib"
pipe = joblib.load(MODEL_FILE)
feature_cols = json.load(open("feature_list.json"))

# --- Labels, defaults, and sensible ranges ---
LABELS = {
    "RIDAGEYR": "Age (years)",
    "RIAGENDR": "Gender (1=Male, 2=Female)",
    "BMXBMI":   "BMI (kg/m²)",
    "LBXGLU":   "Fasting Glucose (mg/dL)",
    "LBXGH":    "Glucose (mg/dL, alt measure)",
    "BPXSY1":   "Systolic BP (mmHg)",
    "BPXDI1":   "Diastolic BP (mmHg)",
    "BPXPULS":  "Pulse (bpm)",
    "PAD680":   "Physical Activity (minutes)"
}
RANGES = {
    "RIDAGEYR": (18, 90),
    "BMXBMI":   (10.0, 70.0),
    "LBXGLU":   (40.0, 400.0),
    "LBXGH":    (40.0, 400.0),
    "BPXSY1":   (70.0, 250.0),
    "BPXDI1":   (30.0, 150.0),
    "BPXPULS":  (30.0, 220.0),
    "PAD680":   (0.0, 10000.0),
}
DEFAULTS = {"RIDAGEYR":50,"RIAGENDR":1,"BMXBMI":28,"LBXGLU":100,"LBXGH":100,"BPXSY1":120,"BPXDI1":80,"BPXPULS":75,"PAD680":300}

# --- Sidebar: threshold & info ---
st.sidebar.header("Settings")
threshold = st.sidebar.slider("Decision threshold", 0.0, 1.0, 0.50, 0.01)
st.sidebar.caption("Predicted probability ≥ threshold ⇒ class = 1 (Diabetes)")

# --- Main UI: inputs ---
st.title("🩺 Diabetes Risk Predictor (NHANES)")
st.markdown("Enter the values below and click **Predict**.")

cols = st.columns(3)
vals = {}
for i, col in enumerate(feature_cols):
    c = cols[i % 3]
    label = LABELS.get(col, col)
    if col == "RIAGENDR":
        vals[col] = c.selectbox(label, [1, 2], index=0, help="1 = Male, 2 = Female")
    else:
        lo, hi = RANGES.get(col, (0.0, 10000.0))
        vals[col] = c.number_input(label, value=float(DEFAULTS.get(col, 0.0)),
                                   min_value=float(lo), max_value=float(hi), step=1.0)

# --- Predict ---
if st.button("Predict"):
    X_new = pd.DataFrame([[vals[c] for c in feature_cols]], columns=feature_cols)
    proba = pipe.predict_proba(X_new)[:, 1][0]
    pred  = int(proba >= threshold)

    st.subheader("Result")
    st.metric("Estimated diabetes probability", f"{proba:.3f}")
    st.write("Threshold:", f"{threshold:.2f}")
    st.write("Prediction:", "**Diabetes (1)**" if pred == 1 else "**No Diabetes (0)**")

    # --- SHAP explanation (for tree-based pipelines) ---
    # --- SHAP explanation (robust plotting) ---
with st.expander("Explain this prediction (SHAP)"):
    try:
        import shap
        import numpy as np
        import matplotlib.pyplot as plt

        # Get steps from the pipeline
        imputer = pipe.named_steps.get("imputer")
        model   = pipe.named_steps.get("model")

        if model is None:
            st.info("SHAP: could not find the model step in the pipeline.")
        else:
            # Transform input exactly as the pipeline would
            X_imp = imputer.transform(X_new) if imputer else X_new.values

            # Build explainer and compute SHAP values
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_imp)  # may be list (old) or ndarray (new)

            # Select values for positive class and figure out base value
            try:
                if isinstance(sv, np.ndarray) and sv.ndim == 3:
                    # Newer SHAP: (n_samples, n_features, n_classes)
                    values = sv[0, :, 1]
                    base = explainer.expected_value[1] if isinstance(
                        explainer.expected_value, (list, np.ndarray)
                    ) else explainer.expected_value
                elif isinstance(sv, list) and len(sv) == 2:
                    # Older SHAP: list per class [class0, class1]
                    values = sv[1][0]
                    base = explainer.expected_value[1] if isinstance(
                        explainer.expected_value, (list, np.ndarray)
                    ) else explainer.expected_value
                else:
                    # Fallbacks
                    values = sv[0] if isinstance(sv, np.ndarray) else np.array(sv).ravel()
                    base = explainer.expected_value if not isinstance(
                        explainer.expected_value, (list, np.ndarray)
                    ) else explainer.expected_value[0]
            except Exception:
                values = sv[0] if isinstance(sv, np.ndarray) else np.array(sv).ravel()
                base = explainer.expected_value if not isinstance(
                    explainer.expected_value, (list, np.ndarray)
                ) else explainer.expected_value[0]

            # Build Explanation and plot
            exp = shap.Explanation(
                values=values,
                base_values=base,
                data=X_new.values[0],
                feature_names=list(X_new.columns),
            )

            # IMPORTANT: draw to the current matplotlib figure, then pass it to Streamlit
            plt.figure()
            shap.plots.waterfall(exp, show=False)
            st.pyplot(plt.gcf(), clear_figure=True)
            plt.close()

    except ModuleNotFoundError:
        st.warning("SHAP is not installed. Run: pip install shap")
    except Exception as e:
        st.error(f"SHAP failed: {e}")

st.caption("Educational demo — not medical advice.")
