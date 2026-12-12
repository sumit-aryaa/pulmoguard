# PulmoGuard

**Explainable machine learning for COPD (Chronic Obstructive Pulmonary Disease) risk, designed as a remote patient monitoring (RPM) system.**

COPD is the third leading cause of death worldwide ([WHO](https://www.who.int/news-room/fact-sheets/detail/chronic-obstructive-pulmonary-disease-(COPD))). Flare-ups start at home, between clinic visits, where nobody is watching the patient's lungs. Doctors also won't act on an AI risk score they can't check. PulmoGuard monitors patients at home, predicts COPD risk, and explains every prediction with **SHAP** and **LIME**, so the clinician sees *why* an alert was raised.

> Student research prototype. Not a medical device and not for clinical use.

## Architecture

![PulmoGuard RPM architecture](docs/architecture.png)

1. **At the patient:** a digital stethoscope records lung sounds; a pulse oximeter and a chest band record SpO2, heart rate and breathing rate; an app stores age, gender and smoking status.
2. **Edge gateway (phone or Raspberry Pi):** checks recording quality, removes noise, cuts 5-second segments and extracts features.
3. **Secure ingestion:** encrypted upload into a per-patient time-series store.
4. **Three models:** acoustic (COPD severity 0–4 from lung sounds), vitals trend (change from the patient's own baseline), and clinical risk (baseline risk from the patient profile).
5. **Fusion and explainability:** one risk score with its reasons (SHAP, LIME, Grad-CAM).
6. **Outputs:** alerts to the care team, a patient app and a clinician dashboard. Doctor corrections are fed back as new training labels.

The full write-up is in [`docs/PulmoGuard_RPM_Architecture.pdf`](docs/PulmoGuard_RPM_Architecture.pdf). The datasets for each part are in [`docs/PulmoGuard_RPM_Datasets.pdf`](docs/PulmoGuard_RPM_Datasets.pdf).

## What is implemented

| Part | Status |
| --- | --- |
| Clinical risk model + explainability (SHAP, LIME, PDP) | **Trained and evaluated on real data** (Exasens) |
| Live monitoring demo, clinician dashboard and interactive website | **Working** (`src/demo.py`, `app/dashboard.py`, `app/web/index.html` + `analysis.html`) |
| Acoustic model (MFCC + random forest, CNN + Grad-CAM), fusion | Code written and tested on synthetic data; needs the lung-sound datasets |
| Vitals trend model | Designed; the website uses the published NEWS2 rules on simulated vitals in its place |

## Results (clinical model, Exasens data)

| Setting | Patients | Best model | Cross-validated AUC | Test AUC [95% CI] |
| --- | --- | --- | --- | --- |
| Age, gender, smoking | 319 (79 COPD) | Logistic regression | 0.934 ± 0.002 | 0.915 [0.83–0.97] |
| Same + saliva sensor | 90 (35 COPD) | Random forest | 0.951 ± 0.003 | small test set (18) |
| Saliva patients, without saliva | 90 (35 COPD) | SVM | 0.975 ± 0.004 | small test set (18) |

**Key findings**
- **Age alone scores AUC 0.904.** COPD patients in this dataset average 71 years and healthy controls 40, so most of the accuracy comes from the age gap. SHAP and LIME both show age as the top factor, followed by smoking.
- **The saliva sensor adds no measurable value** on this data.
- **The data audit found three problems:** diagnosis-dependent missing values, 80 duplicated records and 10 off-scale readings. All three are handled before training, and saliva is never imputed, because imputing it would leak the label.
- So the real value of the system has to come from the lung-sound and vitals models, which track change in the same patient over time.

Full numbers are in [`results/RESULTS.md`](results/RESULTS.md); figures are in [`results/`](results/).

| SHAP: what drives the prediction | Partial dependence: risk vs age and smoking |
| --- | --- |
| ![SHAP](results/shap_beeswarm_saliva.png) | ![PDP](results/pdp_demographics.png) |

## Run it

Requires Python 3.10+.

```bash
git clone https://github.com/sumit-aryaa/pulmoguard.git
cd pulmoguard
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**1. Live demo (about 15 seconds).** This runs the data audit, trains and compares the models, then simulates patients arriving one by one, showing each one's COPD risk, the SHAP reasons and an alert when risk is high.

```bash
python src/demo.py
```

**2. Train the models used by the dashboard (about 1–2 minutes each).**

```bash
python src/train_clinical.py binary demographics
python src/train_clinical.py binary saliva
python src/explain.py binary demographics      # optional: regenerates the SHAP/LIME figures
```

**3. Clinician dashboard.** This opens in the browser at http://localhost:8501. Enter a patient's age, gender and smoking status to see the risk and its SHAP explanation.

```bash
streamlit run app/dashboard.py
```

**4. Interactive website (no Python needed to view it).** Two linked pages in a hospital-style theme: a dashboard (`index.html`) and an analysis page (`analysis.html`).

Open `app/web/index.html` in a browser, or serve it on localhost:

```bash
python -m http.server 8000 --directory app/web    # then open http://localhost:8000
```

The dashboard has four sections, each with its own colour (like hospital signs):
- **Risk explorer (blue):** change age, sex and smoking on the patient wristband, see the risk and its SHAP explanation, drag the patient along the age curve, and compare "what if" cases.
- **Ward monitoring (green):** a bedside-style monitor streaming simulated oxygen saturation, breathing rate, heart rate, blood pressure and temperature from the patient's home, scored with the NEWS2 early-warning rules. It has flare-up scenarios, sliders to set readings by hand, flashing alarms, and an alert log that explains each alert.
- **Model check (purple):** move the alert threshold and watch sensitivity, specificity, the confusion matrix and the ROC point change. Compare the model against age alone, and click any test patient to load them.
- **Data (grey):** the data audit and how the model was built.

The orange **Open analysis** button opens `analysis.html` with the same patient and threshold (they are passed in the link, for example `analysis.html?age=72&sex=1&smoke=2&thr=50`). It has nine interactive analyses: a risk map for every age, sex and smoking combination; who is in the data; how each factor changes the prediction (SHAP, with LIME for comparison); choosing the alert threshold; the cost of missed patients against false alarms; precision and recall; calibration; the six-model comparison with and without SMOTE; and the saliva sensor experiment. Click a cell or a dot to load that patient. **Back to dashboard** returns with the patient kept.

#### How to implement the website from scratch

The pages are plain HTML, CSS and JavaScript with no frameworks. The trained model's numbers are written into the page, and the browser does the maths, so nothing runs on a server.

1. **Set up Python** (see the top of this section) and install the requirements.
2. **Train the model and write the results** that the pages read:
   ```bash
   python src/train_clinical.py binary demographics   # model comparison -> results/clinical_cv_demographics_binary.csv
   python src/train_clinical.py binary saliva         # saliva cohorts   -> results/clinical_summary_*_binary.json
   python src/explain.py binary demographics          # SHAP and LIME    -> results/explain_summary_demographics_binary.json
   ```
   The six-model comparison needs `xgboost`, `lightgbm` and `catboost` (`pip install -r requirements-full.txt`). Without them, only logistic regression, random forest and SVM are compared.
3. **Build the pages:**
   ```bash
   python src/build_web_app.py
   ```
   This trains the logistic-regression model on age, sex and smoking (80% of patients, the same split as the paper), then:
   - exports its coefficients, the 255 training patients used as the SHAP background, the 64 test patients with their predictions, the 319-patient cohort and the metrics, as JSON;
   - reads the model comparison, the saliva results and the SHAP/LIME summary from `results/`;
   - fills `app/web/template.html` and `app/web/analysis_template.html`, putting `theme.css` in place of `__THEME_CSS__` and the JSON in place of `__MODEL_JSON__`;
   - writes `app/web/index.html` and `app/web/analysis.html`. Each is a single self-contained file.

   It should print `CV AUC 0.934 +/- 0.002 | test AUC 0.915 | age alone 0.904`.
4. **Open or serve the pages** as shown above. Keep `index.html` and `analysis.html` in the same folder so the button links work.

**What runs in the browser:**
- **Risk:** the logistic regression `p = 1 / (1 + e^-(b + sum of w_i * (x_i - mean_i) / sd_i))`, using the exported weights.
- **SHAP:** exact Shapley values over the 3 features (all 8 feature subsets), averaged over the training background. They match the Python SHAP output.
- **Alerts:** NEWS2 scoring (Royal College of Physicians, 2017), including Scale 2 for COPD patients with an 88–92% oxygen target. An alert opens when the level rises and closes only when the score falls back to 2 or less, so it does not flicker.
- **Charts:** drawn as SVG by hand-written JavaScript.

**To change the look**, edit `app/web/theme.css` (colours are CSS variables at the top), then run `python src/build_web_app.py` again. Edit the templates, not `index.html` or `analysis.html`, because those are overwritten on every build.

**Full pipeline** (all experiments whose data is present): `python src/run_all.py`. For the lung-sound branch, install `requirements-full.txt` and add the datasets listed in `docs/PulmoGuard_RPM_Datasets.pdf` under `data/raw/`.

## Project structure

```
pulmoguard/
├── app/dashboard.py            Streamlit clinician dashboard
├── app/web/
│   ├── index.html              interactive dashboard (built, open in any browser)
│   ├── analysis.html           analysis page (built)
│   ├── template.html           dashboard source
│   ├── analysis_template.html  analysis page source
│   └── theme.css               shared hospital theme
├── src/
│   ├── demo.py                 live monitoring demo
│   ├── build_web_app.py        builds the interactive website from the trained model
│   ├── preprocess_clinical.py  data audit and patient cohorts
│   ├── train_clinical.py       6 models, with/without SMOTE, repeated cross-validation
│   ├── explain.py              SHAP, LIME, agreement, stability, partial dependence
│   ├── preprocess_audio.py     lung-sound cleaning and features (MFCC, spectrogram)
│   ├── train_acoustic.py       acoustic model (random forest)
│   ├── train_cnn.py            acoustic model (CNN + Grad-CAM)
│   ├── fusion.py               late fusion of the branches
│   ├── run_all.py              runs every available experiment, writes RESULTS.md
│   ├── make_synthetic.py       fake data for testing the code only
│   └── config.py               paths and settings
├── data/raw/Exasens.csv        clinical dataset
├── results/                    metrics, figures, RESULTS.md
└── docs/                       architecture, datasets and paper draft PDFs
```

## Data

`data/raw/Exasens.csv` is the **Exasens** dataset from the UCI Machine Learning Repository ([link](https://archive.ics.uci.edu/dataset/523/exasens)), by P. S. Zarrin, N. Roeckendorf and C. Wenger, licensed CC BY 4.0. It is included unchanged.

## Author

**Sumit Arya** · B.E. Computer Science, BMS College of Engineering · [GitHub](https://github.com/sumit-aryaa)
