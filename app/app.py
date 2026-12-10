import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Iris Species Classifier",
    page_icon="🌸",
    layout="centered"
)

# ── Load model ────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH  = os.path.join(BASE_DIR, 'models', 'Iris_model.pkl')
METRICS_PATH = os.path.join(BASE_DIR, 'models', 'model_metrics.json')

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)

model_data = load_model()
pipeline   = model_data['pipeline']
le         = model_data['label_encoder']
metrics    = load_metrics()

# ── Species info ──────────────────────────────────────────────────────────────
SPECIES_INFO = {
    'setosa':          {'emoji': '🌸', 'color': '#2ecc71', 'desc': 'Small flowers, found in Arctic and alpine regions.'},
    'versicolor':      {'emoji': '💜', 'color': '#3498db', 'desc': 'Medium-sized, common in North America.'},
    'virginica':       {'emoji': '❤️', 'color': '#e74c3c', 'desc': 'Largest of the three, found in eastern North America.'},
    'Iris-setosa':     {'emoji': '🌸', 'color': '#2ecc71', 'desc': 'Small flowers, found in Arctic and alpine regions.'},
    'Iris-versicolor': {'emoji': '💜', 'color': '#3498db', 'desc': 'Medium-sized, common in North America.'},
    'Iris-virginica':  {'emoji': '❤️', 'color': '#e74c3c', 'desc': 'Largest of the three, found in eastern North America.'},
}

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🌸 Iris Species Classifier")
st.markdown("Enter petal and sepal measurements to predict the iris species.")
st.divider()

# ── Sidebar — Model Info ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Model Info")
    st.metric("Best Model",    metrics.get('best_model', 'N/A'))
    st.metric("Test Accuracy", f"{metrics.get('test_accuracy', 0):.2%}")
    st.metric("CV Accuracy",   f"{metrics.get('cv_accuracy', 0):.2%}")

    st.divider()
    st.subheader("All Models")
    for name, m in metrics.get('all_models', {}).items():
        st.write(f"**{name}** — {m['test_accuracy']:.2%}")

# ── Input sliders ─────────────────────────────────────────────────────────────
st.subheader("🔢 Enter Measurements (cm)")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.8, 0.1)
    sepal_width  = st.slider("Sepal Width",  2.0, 4.5, 3.0, 0.1)

with col2:
    petal_length = st.slider("Petal Length", 1.0, 7.0, 4.0, 0.1)
    petal_width  = st.slider("Petal Width",  0.1, 2.5, 1.2, 0.1)

# ── Predict ───────────────────────────────────────────────────────────────────
st.divider()

if st.button("🌸 Predict Species", use_container_width=True, type="primary"):
    input_df = pd.DataFrame([{
        'sepal length (cm)': sepal_length,
        'sepal width (cm)':  sepal_width,
        'petal length (cm)': petal_length,
        'petal width (cm)':  petal_width,
    }])

    pred    = pipeline.predict(input_df)[0]
    species = le.inverse_transform([pred])[0]
    info    = SPECIES_INFO[species]

    st.success(f"### {info['emoji']}  Predicted Species: **{species.capitalize()}**")
    st.markdown(f">{info['desc']}")

    st.divider()
    st.subheader("📋 Input Summary")
    st.dataframe(input_df.rename(columns={
        'sepal length (cm)': 'Sepal Length',
        'sepal width (cm)':  'Sepal Width',
        'petal length (cm)': 'Petal Length',
        'petal width (cm)':  'Petal Width',
    }), use_container_width=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Built with Scikit-learn · Streamlit | Iris Classification Demo")
