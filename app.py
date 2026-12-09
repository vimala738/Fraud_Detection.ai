"""
Smart Financial Fraud Detection System
--------------------------------------
Streamlit web app.

Run with:  python -m streamlit run app.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Config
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
# Prediction helpers
# ----------------------------------------------------------------------------
def preprocess(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Order columns and scale features the same way as in training."""
    scaler = bundle["scaler"]
    features = bundle["features"]
    df_ordered = df[features].copy()

    scaled_values = scaler.transform(df_ordered)
    return pd.DataFrame(scaled_values, columns=features, index=df.index)


def predict(df: pd.DataFrame, bundle: dict, threshold: float):
    """Return fraud probability and label for each row."""
    X = preprocess(df, bundle)
    proba = bundle["model"].predict_proba(X)[:, 1]
    label = (proba >= threshold).astype(int)
    return proba, label


def risk_level(p: float) -> str:
    if p >= 0.8:
        return "🔴 High"
    if p >= 0.5:
        return "🟠 Medium"
    if p >= 0.2:
        return "🟡 Low"
    return "🟢 Very Low"


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
def page_home(df):
    st.title("🛡️ Smart Financial Fraud Detection System")
    st.write(
        "This app uses a machine learning model to detect fraudulent "
        "financial transactions. Use the sidebar to check a single "
        "transaction, upload a batch file, or explore the dataset."
    )

    if df is None:
        st.warning("Dataset not found.")
        return

    target_col = "fraud" if "fraud" in df.columns else "Class"
    amount_col = "amount" if "amount" in df.columns else "Amount"

    total = len(df)
    frauds = int(df[target_col].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Fraud Cases", f"{frauds:,}")
    c3.metric("Fraud Rate", f"{frauds / total * 100:.3f}%")
    c4.metric("Avg. Amount", f"${df[amount_col].mean():,.2f}")

    st.subheader("Sample Data")
    st.dataframe(df.head(10), width="stretch")


def page_single(bundle, df, threshold):
    st.title("🔍 Single Transaction Check")

    features = bundle["features"]
    target_col = "fraud" if (df is not None and "fraud" in df.columns) else "Class"

    # Quick Sample Buttons if cleaned dataset has the matching columns
    if df is not None and all(f in df.columns for f in features):
        c1, c2, c3 = st.columns(3)
        if c1.button("🎲 Load Random Normal"):
            st.session_state["row"] = df[df[target_col] == 0].sample(1).iloc[0]
        if c2.button("⚠️ Load Random Fraud"):
            st.session_state["row"] = df[df[target_col] == 1].sample(1).iloc[0]
        if c3.button("🧹 Clear / Reset"):
            st.session_state["row"] = None

    row = st.session_state.get("row")

    def default(col, fallback=0.0):
        return float(row[col]) if (row is not None and col in row) else fallback

    st.subheader("Enter Transaction Details")
    c1, c2 = st.columns(2)

    amount = c1.number_input("Amount ($)", min_value=0.0, value=default("amount", 50.0))
    hour_of_day = c2.slider("Hour of Day (0 - 23)", 0, 23, int(default("hour_of_day", 14)))

    c3, c4, c5 = st.columns(3)
    distance_from_home = c3.number_input(
        "Distance from Home (km)", min_value=0.0, value=default("distance_from_home", 5.0)
    )
    distance_from_last_tx = c4.number_input(
        "Distance from Last Transaction (km)", min_value=0.0, value=default("distance_from_last_tx", 1.0)
    )
    ratio_to_median_purchase = c5.number_input(
        "Ratio to Median Purchase", min_value=0.0, value=default("ratio_to_median_purchase", 1.0)
    )

    c6, c7, c8 = st.columns(3)
    used_chip = c6.selectbox(
        "Used Chip?", [1, 0], index=0 if int(default("used_chip", 1)) == 1 else 1,
        format_func=lambda x: "Yes (1)" if x == 1 else "No (0)"
    )
    used_pin = c7.selectbox(
        "Used PIN?", [1, 0], index=0 if int(default("used_pin", 0)) == 1 else 1,
        format_func=lambda x: "Yes (1)" if x == 1 else "No (0)"
    )
    online_order = c8.selectbox(
        "Online Order?", [1, 0], index=0 if int(default("online_order", 0)) == 1 else 1,
        format_func=lambda x: "Yes (1)" if x == 1 else "No (0)"
    )

    if st.button("Analyze Transaction", type="primary"):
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
        input_df = pd.DataFrame([data])

        proba, label = predict(input_df, bundle, threshold)
        p = float(proba[0])

        st.divider()
        if label[0] == 1:
            st.error(f"🚨 FRAUD DETECTED — probability {p:.2%}")
        else:
            st.success(f"✅ Transaction looks legitimate — fraud probability {p:.2%}")

        st.progress(min(p, 1.0))
        st.write(f"**Risk level:** {risk_level(p)}")


def page_batch(bundle, threshold):
    st.title("📂 Batch Prediction")
    features = bundle["features"]
    st.write(f"Upload a CSV with columns: `{', '.join(features)}`")

    file = st.file_uploader("Upload CSV", type=["csv"])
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
    result["Prediction"] = np.where(label == 1, "Fraud", "Legit")

    n_fraud = int(label.sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions", f"{len(result):,}")
    c2.metric("Flagged as Fraud", f"{n_fraud:,}")
    c3.metric("Fraud %", f"{n_fraud / len(result) * 100:.2f}%")

    st.subheader("Flagged Transactions")
    st.dataframe(
        result[result["Prediction"] == "Fraud"].sort_values(
            "Fraud_Probability", ascending=False
        ),
        width="stretch",
    )

    st.download_button(
        "⬇️ Download full results (CSV)",
        result.to_csv(index=False).encode("utf-8"),
        file_name="fraud_predictions.csv",
        mime="text/csv",
    )


def page_insights(df):
    st.title("📊 Data Insights")
    if df is None:
        st.warning("Dataset not found.")
        return

    try:
        import visualization as viz
        viz.show_all(df)
        return
    except (ImportError, AttributeError):
        pass

    target_col = "fraud" if "fraud" in df.columns else "Class"
    amount_col = "amount" if "amount" in df.columns else "Amount"

    st.subheader("Class Distribution")
    st.bar_chart(df[target_col].map({0: "Legit", 1: "Fraud"}).value_counts())

    st.subheader("Average Amount by Class")
    st.bar_chart(df.groupby(df[target_col].map({0: "Legit", 1: "Fraud"}))[amount_col].mean())


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    bundle = load_bundle()
    df = load_dataset()

    st.sidebar.title("🛡️ Fraud Detection")
    page = st.sidebar.radio(
        "Navigation",
        ["Home", "Single Transaction", "Batch Prediction", "Data Insights"],
    )
    threshold = st.sidebar.slider(
        "Fraud threshold", 0.05, 0.95, 0.50, 0.05,
        help="Lower = catches more fraud but more false alarms.",
    )

    if page in ("Single Transaction", "Batch Prediction") and bundle is None:
        st.error(
            f"Model files (`{MODEL_PATH}`, `{SCALER_PATH}`, `{FEATURES_PATH}`) not found. "
            "Run `python train_model.py` first."
        )
        return

    if page == "Home":
        page_home(df)
    elif page == "Single Transaction":
        page_single(bundle, df, threshold)
    elif page == "Batch Prediction":
        page_batch(bundle, threshold)
    else:
        page_insights(df)


if __name__ == "__main__":
    main()
