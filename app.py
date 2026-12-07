"""
Alloy Tensile Strength Predictor - Streamlit app
Run with:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Alloy Strength Predictor", page_icon="🔩", layout="wide")

# ----------------------------------------------------------------------------
# CSS
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
    .stApp { background: linear-gradient(160deg, #f4f7fb 0%, #e8eef7 100%); }
    #MainMenu, footer { visibility: hidden; }

    .hero {
        background: linear-gradient(120deg, #1a365d 0%, #2b6cb0 60%, #4299e1 100%);
        color: white; padding: 28px 34px; border-radius: 18px;
        box-shadow: 0 10px 28px rgba(26, 54, 93, .25); margin-bottom: 22px;
    }
    .hero h1 { margin: 0; font-size: 2.1rem; color: white; }
    .hero p  { margin: 6px 0 0; opacity: .88; font-size: 1.02rem; }

    .card {
        background: white; border-radius: 16px; padding: 22px 24px;
        box-shadow: 0 4px 16px rgba(0,0,0,.07); border: 1px solid #e2e8f0;
    }
    .card h3 { margin-top: 0; color: #1a365d; }

    .result {
        background: linear-gradient(135deg, #2f855a 0%, #48bb78 100%);
        color: white; border-radius: 18px; padding: 26px; text-align: center;
        box-shadow: 0 10px 26px rgba(47,133,90,.3);
    }
    .result .label { font-size: .95rem; opacity: .9; letter-spacing: .06em; text-transform: uppercase; }
    .result .value { font-size: 3.4rem; font-weight: 800; line-height: 1.1; }
    .result .unit  { font-size: 1.2rem; font-weight: 500; }
    .result .range { margin-top: 8px; font-size: .95rem; opacity: .92; }

    .badge {
        display: inline-block; padding: 5px 14px; border-radius: 999px;
        font-weight: 600; font-size: .85rem; margin-top: 12px;
    }
    .badge.low  { background: #fed7d7; color: #9b2c2c; }
    .badge.mid  { background: #fefcbf; color: #744210; }
    .badge.high { background: #c6f6d5; color: #22543d; }

    .kpi { background: #ebf4ff; border-radius: 12px; padding: 12px 14px; text-align: center; }
    .kpi .k { font-size: .75rem; color: #4a5568; text-transform: uppercase; letter-spacing: .05em; }
    .kpi .v { font-size: 1.35rem; font-weight: 700; color: #2b6cb0; }

    .warn { background: #fffaf0; border-left: 5px solid #ed8936; padding: 10px 14px;
            border-radius: 8px; color: #7b341e; margin-top: 12px; font-size: .92rem; }

    div.stButton > button {
        width: 100%; background: linear-gradient(120deg, #2b6cb0, #4299e1);
        color: white; border: none; border-radius: 12px; padding: .7rem 1rem;
        font-weight: 700; font-size: 1.05rem; transition: all .2s;
    }
    div.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(43,108,176,.35); color: white; }

    section[data-testid="stSidebar"] { background: #1a365d; }
    section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Load model + metadata
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE / "best_model.pkl")
    with open(BASE / "model_info.json") as f:
        info = json.load(f)
    return model, info


try:
    model, info = load_artifacts()
except FileNotFoundError:
    st.error("`best_model.pkl` / `model_info.json` not found. Run the notebook first and put the two files next to app.py.")
    st.stop()

features = info["features"]
rng = info["feature_ranges"]
m = info["metrics"]
t_min, t_max = info["target_range"]


def predict(temp, dur, comp):
    row = pd.DataFrame([[temp, dur, comp]], columns=features)
    return float(model.predict(row)[0])


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔩 About the model")
    st.markdown(f"**Type:** {info['model_name']}")
    st.markdown(f"**Target:** `{info['target']}`")
    st.markdown("---")
    st.markdown("### Performance (test set)")
    st.markdown(f"- **R²** : {m['R2']:.3f}")
    st.markdown(f"- **MAE** : {m['MAE']:.2f} MPa")
    st.markdown(f"- **RMSE** : {m['RMSE']:.2f} MPa")
    st.markdown(f"- **CV R²** : {m['CV_R2']:.3f}")
    st.markdown("---")
    st.caption("Predictions are only reliable inside the ranges of the training data.")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <h1>🔩 Alloy Tensile Strength Predictor</h1>
  <p>Choose the process parameters and get an instant estimate of the alloy's tensile strength (MPa).</p>
</div>
""",
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1.15], gap="large")

# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
with left:
    st.markdown('<div class="card"><h3>⚙️ Input parameters</h3>', unsafe_allow_html=True)

    def rounded(v, nd):
        return round(float(v), nd)

    temp = st.slider(
        "🌡️ Temperature (°C)",
        rounded(rng["temperature_C"][0], 0), rounded(rng["temperature_C"][1], 0),
        rounded(rng["temperature_C"][2], 0), step=1.0,
    )
    dur = st.slider(
        "⏱️ Duration (hours)",
        rounded(rng["duration_h"][0], 1), rounded(rng["duration_h"][1], 1),
        rounded(rng["duration_h"][2], 1), step=0.1,
    )
    comp = st.slider(
        "🧪 Composition (%)",
        rounded(rng["composition_pct"][0], 2), rounded(rng["composition_pct"][1], 2),
        rounded(rng["composition_pct"][2], 2), step=0.01,
    )
    go = st.button("🚀 Predict tensile strength")
    st.markdown("</div>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Result
# ----------------------------------------------------------------------------
with right:
    pred = predict(temp, dur, comp)  # live update; button just gives a clear call to action
    lo, hi = pred - m["RMSE"], pred + m["RMSE"]

    q1 = t_min + (t_max - t_min) * 0.33
    q2 = t_min + (t_max - t_min) * 0.66
    if pred < q1:
        badge = '<span class="badge low">Low strength</span>'
    elif pred < q2:
        badge = '<span class="badge mid">Medium strength</span>'
    else:
        badge = '<span class="badge high">High strength</span>'

    st.markdown(
        f"""
<div class="result">
  <div class="label">Estimated tensile strength</div>
  <div class="value">{pred:,.1f} <span class="unit">MPa</span></div>
  <div class="range">Typical error band (± RMSE): {lo:,.1f} – {hi:,.1f} MPa</div>
  {badge}
</div>
""",
        unsafe_allow_html=True,
    )

    st.write("")
    k1, k2, k3 = st.columns(3)
    k1.markdown(f'<div class="kpi"><div class="k">Dataset min</div><div class="v">{t_min:.0f}</div></div>', unsafe_allow_html=True)
    k2.markdown(f'<div class="kpi"><div class="k">Your estimate</div><div class="v">{pred:.0f}</div></div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="kpi"><div class="k">Dataset max</div><div class="v">{t_max:.0f}</div></div>', unsafe_allow_html=True)

    st.write("")
    st.progress(float(np.clip((pred - t_min) / (t_max - t_min), 0, 1)))

    if pred < t_min or pred > t_max:
        st.markdown(
            '<div class="warn">⚠️ This estimate is outside the strength values seen in the training data.</div>',
            unsafe_allow_html=True,
        )

# ----------------------------------------------------------------------------
# Sensitivity curves
# ----------------------------------------------------------------------------
st.markdown("### 📈 How does each parameter affect the strength?")
st.caption("Each curve varies one parameter and keeps the two others at your selected values. The dot is your current choice.")

cols = st.columns(3)
specs = [
    ("temperature_C", "Temperature (°C)", temp),
    ("duration_h", "Duration (h)", dur),
    ("composition_pct", "Composition (%)", comp),
]
current = {"temperature_C": temp, "duration_h": dur, "composition_pct": comp}

for col, (name, label, val) in zip(cols, specs):
    grid = np.linspace(rng[name][0], rng[name][1], 80)
    rows = pd.DataFrame({f: (grid if f == name else current[f]) for f in features})[features]
    ys = model.predict(rows)
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.plot(grid, ys, color="#2b6cb0", lw=2.5)
    ax.fill_between(grid, ys - m["RMSE"], ys + m["RMSE"], color="#4299e1", alpha=.15)
    ax.scatter([val], [pred], color="#e53e3e", zorder=5, s=60)
    ax.set_xlabel(label)
    ax.set_ylabel("MPa")
    ax.grid(alpha=.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    col.pyplot(fig)
    plt.close(fig)

with st.expander("🔍 Show the values sent to the model"):
    st.dataframe(pd.DataFrame([current]), use_container_width=True)
