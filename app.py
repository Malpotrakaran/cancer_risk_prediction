from pathlib import Path
import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cancerdata.csv"
LABEL_MAP = {"Low": 1, "Medium": 2, "High": 3}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}

# Expanded predictors: retain Logistic Regression from the supplied notebook,
# while adding the other usable numeric columns present in its source dataset.
FEATURES = [
    "Age", "Air Pollution", "Alcohol use", "Dust Allergy",
    "OccuPational Hazards", "Genetic Risk", "chronic Lung Disease",
    "Balanced Diet", "Obesity", "Smoking", "Passive Smoker", "Chest Pain",
    "Coughing of Blood", "Fatigue", "Weight Loss", "Shortness of Breath",
    "Wheezing", "Swallowing Difficulty", "Clubbing of Finger Nails",
    "Frequent Cold", "Dry Cough", "Snoring",
]

DISPLAY = {
    "Age": "Age",
    "Air Pollution": "Air pollution exposure",
    "Alcohol use": "Alcohol use",
    "Dust Allergy": "Dust allergy / dust exposure",
    "OccuPational Hazards": "Occupational hazards",
    "Genetic Risk": "Genetic risk (dataset score)",
    "chronic Lung Disease": "Chronic lung disease",
    "Balanced Diet": "Balanced diet (dataset score)",
    "Obesity": "Obesity (dataset score)",
    "Smoking": "Smoking",
    "Passive Smoker": "Second-hand smoke exposure",
    "Chest Pain": "Chest pain",
    "Coughing of Blood": "Coughing up blood",
    "Fatigue": "Fatigue",
    "Weight Loss": "Weight loss",
    "Shortness of Breath": "Shortness of breath",
    "Wheezing": "Wheezing",
    "Swallowing Difficulty": "Difficulty swallowing",
    "Clubbing of Finger Nails": "Clubbing of fingernails",
    "Frequent Cold": "Frequent colds",
    "Dry Cough": "Dry cough",
    "Snoring": "Snoring",
}

st.set_page_config(page_title="Cancer Risk Prediction", page_icon="🫁", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root{--ink:#172033;--muted:#68758a;--blue:#2563eb;--line:#e7ecf3}
html,body,[class*="css"]{font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
.stApp{background:linear-gradient(180deg,#f7f9fc 0%,#f1f5fb 100%);color:var(--ink)}
.block-container{max-width:1120px;padding-top:1.5rem;padding-bottom:4rem}
header[data-testid="stHeader"]{background:transparent}
.hero{padding:2.1rem 2.3rem;border:1px solid rgba(255,255,255,.95);border-radius:26px;background:rgba(255,255,255,.92);box-shadow:0 14px 42px rgba(28,48,82,.06);margin-bottom:1.2rem}
.eyebrow{color:var(--blue);text-transform:uppercase;letter-spacing:.14em;font-size:.72rem;font-weight:800}
.hero h1{font-size:clamp(2rem,5vw,3.1rem);letter-spacing:-.055em;line-height:1.08;margin:.55rem 0 .65rem;color:#101828}
.hero p{color:var(--muted);font-size:.98rem;max-width:760px;line-height:1.7;margin:0}
.card{background:rgba(255,255,255,.95);border:1px solid var(--line);border-radius:20px;padding:1.25rem 1.45rem;margin:.65rem 0 1rem;box-shadow:0 7px 24px rgba(28,48,82,.035)}
.card h3{font-size:1.12rem;letter-spacing:-.025em;margin:0 0 .25rem;color:#182235}
.sub{font-size:.84rem;color:#7b8799;line-height:1.6;margin-bottom:.8rem}
.kicker{color:var(--blue);font-weight:800;font-size:.73rem;letter-spacing:.12em;text-transform:uppercase;margin:.6rem 0}
.stButton>button,div[data-testid="stFormSubmitButton"]>button{border-radius:12px;min-height:2.8rem;border:0;font-weight:700;background:#2563eb;color:white}
.stButton>button:hover,div[data-testid="stFormSubmitButton"]>button:hover{background:#1d4ed8;color:white;border:0}
div[data-baseweb="select"]>div,.stNumberInput input{border-radius:11px!important}
.metric{background:white;border:1px solid var(--line);border-radius:18px;padding:1.15rem 1.25rem;height:100%}
.metric-label{font-size:.72rem;text-transform:uppercase;letter-spacing:.1em;color:#7b8799;font-weight:800}
.metric-value{font-size:2.25rem;font-weight:800;letter-spacing:-.05em;color:#111827;margin:.25rem 0}
.small{font-size:.8rem;color:#7b8799;line-height:1.6}
div[data-testid="stProgressBar"]>div{border-radius:99px}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def train_model():
    df = pd.read_csv(DATA_PATH)
    clean = df[FEATURES + ["Level"]].dropna().copy()
    clean["Level"] = clean["Level"].map(LABEL_MAP)
    clean = clean.dropna(subset=["Level"])
    X = clean[FEATURES].astype(float)
    y = clean["Level"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)
    classifier = LogisticRegression(max_iter=5000)
    classifier.fit(X_train, y_train)
    test_accuracy = accuracy_score(y_test, classifier.predict(X_test))
    ranges = {c: (int(clean[c].min()), int(clean[c].max())) for c in FEATURES}
    return classifier, test_accuracy, ranges, len(clean)

try:
    model, test_accuracy, ranges, row_count = train_model()
except FileNotFoundError:
    st.error("Dataset not found. Keep cancerdata.csv in the same folder as app.py.")
    st.stop()
except Exception as exc:
    st.error(f"Could not train the model: {exc}")
    st.stop()

if "answers" not in st.session_state:
    st.session_state.answers = {f: (35 if f == "Age" else ranges[f][0]) for f in FEATURES}
if "section" not in st.session_state:
    st.session_state.section = 0
if "prediction" not in st.session_state:
    st.session_state.prediction = None

SECTIONS = [
    ("Personal details", "Start with your age." , ["Age"]),
    ("Lifestyle", "Lifestyle-related fields available in the dataset.", ["Alcohol use", "Balanced Diet", "Obesity", "Smoking"]),
    ("Environment & exposure", "Report the closest matching dataset score for your usual exposure.", ["Air Pollution", "Dust Allergy", "OccuPational Hazards", "Passive Smoker"]),
    ("Health history", "These questions cover background health and risk-related fields.", ["Genetic Risk", "chronic Lung Disease"]),
    ("Symptoms", "Select a score for each symptom field.", ["Chest Pain", "Coughing of Blood", "Fatigue", "Weight Loss", "Shortness of Breath", "Wheezing", "Swallowing Difficulty", "Clubbing of Finger Nails", "Frequent Cold", "Dry Cough", "Snoring"]),
]

st.markdown(f"""
<div class="hero">
 <div class="eyebrow">LUNG HEALTH · DATA-BASED ASSESSMENT</div>
 <h1>Cancer Risk Prediction</h1>
 <p>Complete the questionnaire to receive a model-generated category and its confidence score. This is a student project using the supplied dataset and Logistic Regression; it is not a clinical test.</p>
</div>
""", unsafe_allow_html=True)

if st.session_state.prediction is None and st.session_state.section < len(SECTIONS):
    idx = st.session_state.section
    st.progress((idx + 1) / len(SECTIONS))
    title, subtitle, fields = SECTIONS[idx]
    st.markdown(f'<div class="kicker">SECTION {idx+1} OF {len(SECTIONS)}</div><div class="card"><h3>{title}</h3><div class="sub">{subtitle}</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, feature in enumerate(fields):
        lo, hi = ranges[feature]
        with cols[i % 2]:
            if feature == "Age":
                st.session_state.answers[feature] = st.number_input("Age (years)", min_value=lo, max_value=hi, value=max(lo, min(hi, int(st.session_state.answers[feature]))), step=1, help=f"Dataset range: {lo}–{hi} years.")
            else:
                st.session_state.answers[feature] = st.slider(
                    DISPLAY[feature], min_value=lo, max_value=hi,
                    value=max(lo, min(hi, int(st.session_state.answers[feature]))), step=1,
                    help=f"Dataset score from {lo} to {hi}. The original dataset does not define a clinical meaning for each score."
                )
    st.markdown('</div>', unsafe_allow_html=True)
    st.caption("For non-age fields, enter the numeric score that best matches your source data or project assumptions. The dataset does not document the meaning of each score.")
    left, right = st.columns(2)
    with left:
        if idx > 0 and st.button("← Back", use_container_width=True):
            st.session_state.section -= 1
            st.rerun()
    with right:
        button_label = "Review answers →" if idx == len(SECTIONS)-1 else "Continue →"
        if st.button(button_label, type="primary", use_container_width=True):
            if idx < len(SECTIONS)-1:
                st.session_state.section += 1
            else:
                st.session_state.section = len(SECTIONS)
            st.rerun()
    if st.session_state.section == len(SECTIONS):
        st.rerun()

if st.session_state.prediction is None and st.session_state.section == len(SECTIONS):
    st.markdown('<div class="card"><h3>Review your responses</h3><div class="sub">Check your entries before running the model.</div></div>', unsafe_allow_html=True)
    review = pd.DataFrame([{"Question": DISPLAY[f], "Value": st.session_state.answers[f]} for f in FEATURES])
    st.dataframe(review, hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("← Edit answers", use_container_width=True):
            st.session_state.section = len(SECTIONS)-1
            st.rerun()
    with c2:
        if st.button("Generate prediction", type="primary", use_container_width=True):
            row = pd.DataFrame([[st.session_state.answers[f] for f in FEATURES]], columns=FEATURES)
            predicted = int(model.predict(row)[0])
            probabilities = model.predict_proba(row)[0]
            scores = {LABEL_NAMES[int(k)]: float(v) for k, v in zip(model.classes_, probabilities)}
            st.session_state.prediction = {"label": LABEL_NAMES[predicted], "confidence": max(scores.values()), "scores": scores, "row": row}
            st.rerun()

if st.session_state.prediction is not None:
    result = st.session_state.prediction
    st.markdown("---")
    st.markdown("## Prediction result")
    a, b = st.columns([1, 1.15], gap="large")
    with a:
        st.markdown(f'<div class="metric"><div class="metric-label">Predicted dataset category</div><div class="metric-value">{result["label"]}</div><div class="small">The class selected by the Logistic Regression model.</div></div>', unsafe_allow_html=True)
    with b:
        st.markdown(f'<div class="metric"><div class="metric-label">Model confidence</div><div class="metric-value">{result["confidence"]*100:.1f}%</div><div class="small">Highest class probability returned by Logistic Regression. This is not the probability that you have cancer.</div></div>', unsafe_allow_html=True)
    st.markdown("### Class probability scores")
    for name in ["Low", "Medium", "High"]:
        score = result["scores"].get(name, 0.0)
        st.write(f"**{name}** · {score*100:.1f}%")
        st.progress(float(score))
    st.info(f"Held-out test accuracy on this dataset split: {test_accuracy*100:.1f}% ({row_count} usable records; 70/30 split, random_state=42). This is a dataset performance metric, not a guarantee for individual users or real-world patients.")
    st.warning("Important: This model is not clinically validated and cannot diagnose, screen for, or rule out lung cancer. The dataset's numeric scores are not clinically defined in the supplied notebook, so the questionnaire values require assumptions. If you have concerning symptoms, seek advice from a qualified healthcare professional. Coughing up blood or significant breathing difficulty needs prompt medical attention.")
    with st.expander("View the values sent to the model"):
        st.dataframe(result["row"], use_container_width=True, hide_index=True)
    if st.button("Start a new assessment", type="primary", use_container_width=True):
        st.session_state.prediction = None
        st.session_state.section = 0
        st.session_state.answers = {f: (35 if f == "Age" else ranges[f][0]) for f in FEATURES}
        st.rerun()

with st.expander("About this model"):
    st.write("The supplied notebook uses Logistic Regression and selects 11 predictors for its final model. This expanded interface keeps Logistic Regression but adds the other numeric predictor columns available in the supplied CSV (excluding the record index, patient ID, gender code, and target). The expanded predictor set is therefore a project extension, not the exact final feature list from the notebook.")
    st.write("The confidence figure is the model's largest class probability. It is not calibrated clinical confidence and must not be interpreted as an individual's probability of having cancer.")
    st.write(f"Training data: {row_count} records. Test split: 30%. Test accuracy: {test_accuracy*100:.1f}%.")

st.markdown('<div class="small">Cancer Risk Prediction · Educational project demonstration · Not for clinical use</div>', unsafe_allow_html=True)
