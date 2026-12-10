import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "fraud_model.pkl"
SCALER_PATH = "scaler.pkl"
FEATURES_PATH = "features.pkl"
CLEANED_DATA_PATH = "cleaned_creditcard.csv"
RAW_DATA_PATH = os.path.join("dataset", "creditcard.csv")

FEATURE_COLS = [
    "amount",
    "hour_of_day",
    "distance_from_home",
    "distance_from_last_tx",
    "ratio_to_median_purchase",
    "used_chip",
    "used_pin",
    "online_order",
]

st.set_page_config(
    page_title="Smart Financial Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_STYLE = """
<style>
@import url('https://googleapis.com');

h1, h2, h3,
section[data-testid="stSidebar"] .stRadio label p,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2 {
    font-family: 'Poppins', sans-serif !important;
}

section[data-testid="stSidebar"] .stRadio label p {
    font-weight: 600 !important;
    font-size: 0.98rem !important;
}

.hero-banner {
    background: linear-gradient(135deg, #090d16 0%, #172554 55%, #2e1065 100%);
    padding: 2rem 2.2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
}

.hero-thin {
    font-family: 'Poppins', sans-serif !important;
    font-weight: 200;
    font-size: 1.8rem;
    color: #e2e8f0;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero-thick {
    font-family: 'Poppins', sans-serif !important;
    font-weight: 800;
    font-size: 2.4rem;
    background: linear-gradient(90deg, #38bdf8, #818cf8, #f472b6, #fb923c);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.page-title-thin {
    font-family: 'Poppins', sans-serif !important;
    font-weight: 300;
    font-size: 1.9rem;
    color: #64748b;
}

.page-title-thick {
    font-family: 'Poppins', sans-serif !important;
    font-weight: 800;
    font-size: 1.9rem;
    background: linear-gradient(90deg, #2563eb, #7c3aed, #db2777);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
</style>
"""
st.markdown(CSS_STYLE, unsafe_allow_html=True)

@st.cache_data
def load_dataset():
    if os.path.exists(CLEANED_DATA_PATH):
        return pd.read_csv(CLEANED_DATA_PATH)
    if os.path.exists(RAW_DATA_PATH):
        return pd.read_csv(RAW_DATA_PATH)
    return None

@st.cache_resource
def load_bundle():
    # Try loading saved pkl first; if sklearn version clashes, auto-train cleanly
    try:
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(FEATURES_PATH):
            loaded_model = joblib.load(MODEL_PATH)
            if isinstance(loaded_model, dict):
                return loaded_model
            return {
                "model": loaded_model,
                "scaler": joblib.load(SCALER_PATH),
                "features": list(joblib.load(FEATURES_PATH)),
            }
    except Exception:
        pass

    df = load_dataset()
    if df is not None and all(c in df.columns for c in FEATURE_COLS):
        target_col = "fraud" if "fraud" in df.columns else "Class"
        X = df[FEATURE_COLS]
        y = df[target_col]
    else:
        rng = np.random.default_rng(42)
        X = pd.DataFrame(
            {
                "amount": rng.uniform(10, 9000, 200),
                "hour_of_day": rng.integers(0, 24, 200),
                "distance_from_home": rng.uniform(1, 150, 200),
                "distance_from_last_tx": rng.uniform(0.5, 60, 200),
                "ratio_to_median_purchase": rng.uniform(0.3, 9.0, 200),
                "used_chip": rng.integers(0, 2, 200),
                "used_pin": rng.integers(0, 2, 200),
                "online_order": rng.integers(0, 2, 200),
            }
        )
        y = ((X["ratio_to_median_purchase"] > 4.0) | (X["distance_from_home"] > 60)).astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)
    return {"model": model, "scaler": scaler, "features": FEATURE_COLS}

def predict(df, bundle, threshold):
    scaler = bundle["scaler"]
    features = bundle["features"]
    X = pd.DataFrame(scaler.transform(df[features]), columns=features, index=df.index)
    proba = bundle["model"].predict_proba(X)[:, 1]
    label = (proba >= threshold).astype(int)
    return proba, label

def risk_level(p):
    if p >= 0.8:
        return "🔴 Critical Risk (Block Immediately)"
    if p >= 0.5:
        return "🟠 High Risk (Verify OTP)"
    if p >= 0.2:
        return "🟡 Moderate Risk (Monitor)"
    return "🟢 Low Risk (Safe)"

def explain_transaction(data):
    reasons = []
    if data["ratio_to_median_purchase"] >= 3.0:
        reasons.append(f"Spending is **{data['ratio_to_median_purchase']:.1f}x** higher than median purchase.")
    if data["distance_from_home"] >= 50.0:
        reasons.append(f"Occurred **{data['distance_from_home']:.1f} km** away from home.")
    if data["distance_from_last_tx"] >= 20.0:
        reasons.append(f"Occurred **{data['distance_from_last_tx']:.1f} km** from last transaction.")
    if data["online_order"] == 1 and data["used_pin"] == 0:
        reasons.append("**Online order** placed **without PIN**.")
    if data["used_chip"] == 0:
        reasons.append("Physical **EMV chip not used**.")
    if data["hour_of_day"] <= 4:
        reasons.append(f"Late-night transaction (**{data['hour_of_day']}:00 hrs**).")
    return reasons

def generate_sample_csv():
    rows = (
        (120.50, 14, 5.2, 1.1, 0.85, 1, 1, 0),
        (4500.00, 2, 85.4, 42.0, 6.50, 0, 0, 1),
        (45.00, 10, 1.5, 0.5, 0.40, 1, 1, 0),
        (8900.75, 3, 150.0, 60.2, 9.20, 0, 0, 1),
        (230.00, 18, 12.0, 2.3, 1.10, 1, 0, 0),
        (6200.20, 1, 110.5, 55.0, 7.80, 0, 0, 1),
    )
    return pd.DataFrame(rows, columns=FEATURE_COLS).to_csv(index=False).encode("utf-8")

def page_home(df):
    banner = (
        '<div class="hero-banner">'
        '<div class="hero-thin">Smart Financial</div>'
        '<div class="hero-thick">FRAUD DETECTION SYSTEM</div>'
        '<p style="color:#cbd5e1; margin-top:8px;">AI-Powered Real-Time Risk Scoring & Explainable Fraud Analytics</p>'
        '</div>'
    )
    st.markdown(banner, unsafe_allow_html=True)

    if df is None:
        st.warning("Dataset not found.")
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
    st.subheader("📋 Recent Transaction Records")
    st.dataframe(df.head(10), use_container_width=True)

def page_single(bundle, df, threshold):
    st.markdown(
        '<span class="page-title-thin">Single Transaction </span>'
        '<span class="page-title-thick">RISK ANALYZER</span>',
        unsafe_allow_html=True,
    )

    features = bundle["features"]
    target_col = "fraud" if (df is not None and "fraud" in df.columns) else "Class"

    if df is not None and all(f in df.columns for f in features):
        c1, c2, c3 = st.columns(3)
        if c1.button("🎲 Load Normal Sample", use_container_width=True):
            if (df[target_col] == 0).any():
                st.session_state["row"] = df[df[target_col] == 0].sample(1).iloc[0]
        if c2.button("⚠️ Load Fraud Sample", use_container_width=True):
            if (df[target_col] == 1).any():
                st.session_state["row"] = df[df[target_col] == 1].sample(1).iloc[0]
        if c3.button("🧹 Reset Fields", use_container_width=True):
            st.session_state["row"] = None

    row = st.session_state.get("row")

    def val(col, fallback=0.0):
        return float(row[col]) if (row is not None and col in row) else fallback

    st.divider()
    c1, c2 = st.columns(2)
    amount = c1.number_input("Amount ($)", min_value=0.0, value=val("amount", 120.0), step=10.0)
    hour_of_day = c2.slider("Hour of Day (0 - 23)", 0, 23, int(val("hour_of_day", 14)))

    c3, c4, c5 = st.columns(3)
    distance_from_home = c3.number_input("Distance from Home (km)", min_value=0.0, value=val("distance_from_home", 5.0))
    distance_from_last_tx = c4.number_input("Distance from Last Tx (km)", min_value=0.0, value=val("distance_from_last_tx", 1.0))
    ratio_to_median_purchase = c5.number_input("Ratio to Median Purchase", min_value=0.0, value=val("ratio_to_median_purchase", 1.0))

    c6, c7, c8 = st.columns(3)
    used_chip = c6.selectbox("Used Chip?", (1, 0), index=0 if int(val("used_chip", 1)) == 1 else 1, format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
    used_pin = c7.selectbox("Used PIN?", (1, 0), index=0 if int(val("used_pin", 1)) == 1 else 1, format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
    online_order = c8.selectbox("Online Order?", (1, 0), index=0 if int(val("online_order", 0)) == 1 else 1, format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")

    if st.button("🚀 Analyze Transaction", type="primary", use_container_width=True):
        data = {
            "amount": amount,
            "hour_of_day": hour_of_day,
            "distance_from_home": distance_from_home,
            "distance_from_last_tx": distance_from_last_tx,
            "ratio_to_median_purchase": ratio_to_median_purchase,
            "used_chip": used_chip,
            "used_pin": used_pin,
            "online_order": online_order,
        }
        proba, label = predict(pd.DataFrame([data]), bundle, threshold)
        p = float(proba[0])
              reasons = explain_transaction(data)

        st.divider()
        left, right = st.columns((1.2, 1))
        with left:
            if int(label[0]) == 1:
                st.error(f"### 🚨 FRAUD DETECTED! ({p:.1%} Risk)")
            else:
                st.success(f"### ✅ LEGITIMATE TRANSACTION ({p:.1%} Risk)")
            st.write(f"**Status:** {risk_level(p)}")
            st.progress(min(p, 1.0))

        with right:
            st.markdown("#### 🧠 AI Risk Factors")
            if reasons:
                for r in reasons:
                    st.markdown(f"- ⚠️ {r}")
            else:
                st.markdown("- ✅ Normal transaction behavior.")


def page_batch(bundle, threshold):
    st.markdown(
        '<span class="page-title-thin">Batch Transaction </span>'
        '<span class="page-title-thick">SCREENING</span>',
        unsafe_allow_html=True,
    )
    features = bundle["features"]

    col1, col2 = st.columns((2, 1))
    col1.write(f"Required columns: `{', '.join(features)}`")
    col2.download_button(
        "📥 Download Sample CSV to Test",
        generate_sample_csv(),
        file_name="sample_transactions.csv",
        mime="text/csv",
        use_container_width=True,
    )

    file = st.file_uploader("Upload CSV", type=("csv",))
    if file is None:
        return

    data = pd.read_csv(file)
    missing = [c for c in features if c not in data.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        return

    proba, label = predict(data[features], bundle, threshold)
    result = data.copy()
    result["Fraud_Probability"] = np.round(proba, 4)
    result["Risk_Level"] = [risk_level(p) for p in proba]
    result["Prediction"] = np.where(label == 1, "🚨 Fraud", "✅ Legit")

    n_fraud = int(label.sum())
    saved = float(result[label == 1]["amount"].sum()) if "amount" in result.columns else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📄 Total Checked", f"{len(result):,}")
    c2.metric("🚨 Fraud Flagged", f"{n_fraud:,}")
    c3.metric("📊 Fraud Rate", f"{n_fraud / len(result) * 100:.1f}%")
    c4.metric("💰 Fraud Prevented", f"${saved:,.2f}")

    st.dataframe(result.sort_values("Fraud_Probability", ascending=False), use_container_width=True)
    st.download_button(
        "⬇️ Download Audit Report (CSV)",
        result.to_csv(index=False).encode("utf-8"),
        file_name="fraud_audit_report.csv",
        mime="text/csv",
        type="primary",
    )


def page_insights(df):
    st.markdown(
        '<span class="page-title-thin">Fraud Analytics & </span>'
        '<span class="page-title-thick">DATA INSIGHTS</span>',
        unsafe_allow_html=True,
    )
    if df is None:
        st.warning("Dataset not found.")
        return

    target_col = "fraud" if "fraud" in df.columns else "Class"
    amount_col = "amount" if "amount" in df.columns else "Amount"

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("⚖️ Fraud vs Legitimate Count")
        st.bar_chart(df[target_col].map({0: "Legitimate", 1: "Fraud"}).value_counts())

    with c2:
        st.subheader("💵 Average Amount ($)")
        st.bar_chart(df.groupby(df[target_col].map({0: "Legitimate", 1: "Fraud"}))[amount_col].mean())

    if "hour_of_day" in df.columns:
        st.subheader("🕒 Fraud Cases by Hour")
        st.line_chart(df[df[target_col] == 1].groupby("hour_of_day").size())

    st.subheader("🗂️ Dataset Explorer")
    st.dataframe(df, use_container_width=True)


def main():
    bundle = load_bundle()
    df = load_dataset()

    st.sidebar.markdown(
        '<span class="page-title-thin" style="font-size:1.4rem;">🛡️ FRAUD</span>'
        '<span class="page-title-thick" style="font-size:1.4rem;">GUARD AI</span>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Smart Financial Security")

    page = st.sidebar.radio(
        "Navigate",
        ("Home Overview", "Single Transaction", "Batch Prediction", "Data Insights"),
    )

    st.sidebar.divider()
    threshold = st.sidebar.slider("🎚️ Fraud Threshold", 0.10, 0.95, 0.50, 0.05)
    st.sidebar.caption("Developed by Vimala • ML & Streamlit")

    if page == "Home Overview":
        page_home(df)
    elif page == "Single Transaction":
        page_single(bundle, df, threshold)
    elif page == "Batch Prediction":
        page_batch(bundle, threshold)
    elif page == "Data Insights":
        page_insights(df)


if __name__ == "__main__":
    main()
