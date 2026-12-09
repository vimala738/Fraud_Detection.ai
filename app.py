"""
Smart Financial Fraud Detection System
--------------------------------------
Upgraded Interactive Streamlit Web App.
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Config & Page Setup
# ----------------------------------------------------------------------------
MODEL_PATH = "fraud_model.pkl"
SCALER_PATH = "scaler.pkl"
FEATURES_PATH = "features.pkl"
CLEANED_DATA_PATH = "cleaned_creditcard.csv"
RAW_DATA_PATH = os.path.join("dataset", "creditcard.csv")

st.set_page_config(
    page_title="Smart Financial Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS: Thick & Thin Colorful Hero Title + Uniform Heading Font (Poppins)
st.markdown(
    """
    <style>
    @import url('https://googleapis.com');

    /* Uniform Font ONLY for Headings & Left Sidebar Navigation */
    h1, h2, h3,
    section[data-testid="stSidebar"] .stRadio label p,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        font-family: 'Poppins', sans-serif !important;
        letter-spacing: 0.4px;
    }

    section[data-testid="stSidebar"] .stRadio label p {
        font-weight: 600 !important;
        font-size: 0.98rem !important;
    }

    /* Hero Banner Container */
    .hero-banner {
        background: linear-gradient(135deg, #090d16 0%, #172554 55%, #2e1065 100%);
        padding: 2.2rem 2.4rem;
        border-radius: 18px;
        margin-bottom: 1.6rem;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.22);
        border: 1px solid rgba(148, 163, 184, 0.18);
    }

    /* Thick & Thin Colorful Gradient Heading */
    .hero-title {
        font-family: 'Poppins', sans-serif !important;
        font-size: 2.45rem;
        line-height: 1.2;
        margin: 0 0 0.6rem 0;
    }
    .hero-thin {
        font-weight: 200;
        color: #e2e8f0;
        letter-spacing: 2px;
        text-transform: uppercase;
    }
    .hero-thick {
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #f472b6, #fb923c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: 0.5px;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 1rem;
        margin: 0;
    }

    /* Page Section Gradient Heading */
    .page-heading {
        font-family: 'Poppins', sans-serif !important;
        font-size: 2rem;
        margin-bottom: 0.3rem;
    }
    .page-heading .thin {
        font-weight: 300;
        color: #475569;
    }
    .page-heading .thick {
        font-weight: 800;
        background: linear-gradient(90deg, #2563eb, #7c3aed, #db2777);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Alert Boxes */
    .reason-box {
        background-color: #fff1f2;
        border-left: 5px solid #e11d48;
        padding: 1rem;
        border-radius: 8px;
        color: #881337;
        margin-top: 0.8rem;
    }
    .safe-box {
        background-color: #ecfdf5;
        border-left: 5px solid #10b981;
        padding: 1rem;
        border-radius: 8px;
        color: #065f46;
        margin-top: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    """Load trained model, scaler and feature list."""
    if not os.path.exists(MODEL_PATH):
        return None

    loaded_model = joblib.load(MODEL_PATH)
    if isinstance(loaded_model, dict):
        return loaded_model

    if not (os.path.exists(SCALER_PATH) and os.path.exists(FEATURES_PATH)):
        return None

    return {
        "model": loaded_model,
        "scaler": joblib.load(SCALER_PATH),
        "features": list(joblib.load(FEATURES_PATH)),
    }


@st.cache_data
def load_dataset():
    """Load the cleaned dataset first, or fallback to raw dataset."""
    if os.path.exists(CLEANED_DATA_PATH):
        return pd.read_csv(CLEANED_DATA_PATH)
    if os.path.exists(RAW_DATA_PATH):
        return pd.read_csv(RAW_DATA_PATH)
    return None


# ----------------------------------------------------------------------------
# Prediction & Explainability Helpers
# ----------------------------------------------------------------------------
def preprocess(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    scaler = bundle["scaler"]
    features = bundle["features"]
    df_ordered = df[features].copy()
    scaled_values = scaler.transform(df_ordered)
    return pd.DataFrame(scaled_values, columns=features, index=df.index)


def predict(df: pd.DataFrame, bundle: dict, threshold: float):
    X = preprocess(df, bundle)
    proba = bundle["model"].predict_proba(X)[:, 1]
    label = (proba >= threshold).astype(int)
    return proba, label


def risk_level(p: float) -> str:
    if p >= 0.8:
        return "🔴 Critical Risk (Immediate Action Required)"
    if p >= 0.5:
        return "🟠 High Risk (Verification Needed)"
    if p >= 0.2:
        return "🟡 Moderate Risk (Monitor)"
    return "🟢 Low Risk (Safe)"


def explain_transaction(data: dict) -> list:
    """Generate human-readable risk factors for Explainable AI."""
    reasons = []
    if data.get("ratio_to_median_purchase", 0) >= 3.0:
        reasons.append(
            f"Unusually high spending: **{data['ratio_to_median_purchase']:.1f}x** higher than customer's median purchase."
        )
    if data.get("distance_from_home", 0) >= 50.0:
        reasons.append(
            f"Far from home location: Transaction occurred **{data['distance_from_home']:.1f} km** away from home."
        )
    if data.get("distance_from_last_tx", 0) >= 20.0:
        reasons.append(
            f"Rapid location shift: **{data['distance_from_last_tx']:.1f} km** away from the previous transaction."
        )
    if data.get("online_order", 0) == 1 and data.get("used_pin", 1) == 0:
        reasons.append("High-risk channel: **Online order** placed **without PIN** authentication.")
    if data.get("used_chip", 1) == 0:
        reasons.append("Card security: Physical **EMV chip was not used**.")
    if data.get("hour_of_day", 12) in:
        reasons.append(f"Odd timing: Transaction happened late at night (**{data['hour_of_day']}:00 hrs**).")
    return reasons


def generate_sample_csv() -> bytes:
    """Create a sample CSV matching the model's exact 8 features."""
    sample = pd.DataFrame(
        [
            [120.50, 14, 5.2, 1.1, 0.85, 1, 1, 0],
            [4500.00, 2, 85.4, 42.0, 6.50, 0, 0, 1],
            [45.00, 10, 1.5, 0.5, 0.40, 1, 1, 0],
            [8900.75, 3, 150.0, 60.2, 9.20, 0, 0, 1],
            [230.00, 18, 12.0, 2.3, 1.10, 1, 0, 0],
            [6200.20, 1, 110.5, 55.0, 7.80, 0, 0, 1],
        ],
        columns=[
            "amount",
            "hour_of_day",
            "distance_from_home",
            "distance_from_last_tx",
            "ratio_to_median_purchase",
            "used_chip",
            "used_pin",
            "online_order",
        ],
    )
    return sample.to_csv(index=False).encode("utf-8")


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def page_home(df):
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">
                <span class="hero-thin">Smart Financial</span><br>
                <span class="hero-thick">FRAUD DETECTION SYSTEM</span>
            </div>
            <p class="hero-sub">AI-Powered Real-Time Transaction Monitoring, Risk Scoring & Explainable Fraud Analytics</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df is None:
        st.warning("Dataset not found. Please upload `cleaned_creditcard.csv` to view overview metrics.")
        return

    target_col = "fraud" if "fraud" in df.columns else "Class"
    amount_col = "amount" if "amount" in df.columns else "Amount"

    total = len(df)
    frauds = int(df[target_col].sum())
    fraud_amt = df[df[target_col] == 1][amount_col].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💳 Total Transactions", f"{total:,}")
    c2.metric("🚨 Fraud Cases", f"{frauds:,}")
    c3.metric("📉 Fraud Rate", f"{frauds / total * 100:.2f}%")
    c4.metric("💰 Fraud Volume", f"${fraud_amt:,.2f}")

    st.divider()
    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.subheader("📋 Recent Transaction Records")
        st.dataframe(df.head(10), use_container_width=True)
    with col_right:
        st.subheader("⚡ Quick Guide")
        st.info(
            "**1. Single Transaction:** Test individual card payments with AI risk explanation.\n\n"
            "**2. Batch Prediction:** Upload bulk CSV transactions & download fraud reports.\n\n"
            "**3. Data Insights:** Explore visual fraud patterns & spending trends."
        )


def page_single(bundle, df, threshold):
    st.markdown(
        '<div class="page-heading"><span class="thin">Single Transaction</span> '
        '<span class="thick">RISK ANALYZER</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("Simulate a financial transaction or load sample cases to inspect real-time AI fraud scoring.")

    features = bundle["features"]
    target_col = "fraud" if (df is not None and "fraud" in df.columns) else "Class"

    if df is not None and all(f in df.columns for f in features):
        st.markdown("#### ⚡ Quick Test Presets")
        c1, c2, c3 = st.columns(3)
        if c1.button("🎲 Load Sample Normal Transaction", use_container_width=True):
            if (df[target_col] == 0).any():

