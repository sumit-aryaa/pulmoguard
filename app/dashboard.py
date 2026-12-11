"""Layer 6: clinician report. Run with:  streamlit run app/dashboard.py

Enter one patient's values, get the COPD risk from the clinical branch plus the
SHAP reasons behind it. A second tab shows every figure the experiments produced.
Research prototype only - not a medical device.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import RESULTS  # noqa: E402
from explain import impute, prob_fn, shap_values  # noqa: E402

st.set_page_config(page_title="PulmoGuard", layout="wide")
st.title("PulmoGuard - explainable COPD risk")
st.caption("Research prototype for a student project. Not for clinical use.")

models = {"Demographics only": "clinical_best_demographics_binary.joblib",
          "Demographics + saliva": "clinical_best_saliva_binary.joblib"}
models = {k: v for k, v in models.items() if (RESULTS / v).exists()}
if not models:
    st.error("No trained model yet. Run `python src/run_all.py` first.")
    st.stop()
choice = st.sidebar.radio("Model", list(models))
b = joblib.load(RESULTS / models[choice])
pipe, X_tr = b["model"], b["X_train"]
cls = b["classes"].index("COPD")
med = impute(pipe, X_tr).median()

tab1, tab2 = st.tabs(["Patient report", "Experiment figures"])
with tab1:
    c1, c2 = st.columns([1, 2])
    with c1:
        vals = {"Age": st.number_input("Age", 18, 100, int(med["Age"])),
                "Gender": 1 if st.radio("Gender", ["Female", "Male"], horizontal=True) == "Male" else 0,
                "Smoking": ["Non-smoker", "Ex-smoker", "Active smoker"].index(
                    st.selectbox("Smoking status", ["Non-smoker", "Ex-smoker", "Active smoker"])) + 1}
        saliva = [f for f in b["features"] if f.startswith(("Imag", "Real"))]
        if saliva:
            st.markdown("**Saliva permittivity**")
            for k in saliva:
                vals[k] = st.number_input(k, value=float(med[k]), format="%.2f")
    row = pd.DataFrame([vals])[b["features"]]
    Z = impute(pipe, row)
    p = float(prob_fn(pipe, cls)(Z.values)[0])
    sv = shap_values(pipe, impute(pipe, X_tr), Z, cls)
    with c2:
        level = "High" if p >= 0.5 else "Moderate" if p >= 0.25 else "Low"
        st.metric("Predicted COPD probability", f"{p:.0%}", level + " risk")
        order = np.argsort(-np.abs(sv.values[0]))
        st.markdown("**Top reasons**")
        for j in order[:3]:
            f, v = b["features"][j], sv.values[0][j]
            st.write(f"- {f} = {Z.iloc[0, j]:.2f} -> {'raises' if v > 0 else 'lowers'} risk "
                     f"by {abs(v):.2f}")
        fig = plt.figure()
        shap.plots.waterfall(sv[0], show=False)
        st.pyplot(fig, clear_figure=True)

with tab2:
    for png in sorted(RESULTS.glob("*.png")):
        st.subheader(png.stem.replace("_", " "))
        st.image(str(png))
    for js in sorted(RESULTS.glob("*summary*.json")):
        with st.expander(js.name):
            st.json(json.load(open(js)))
