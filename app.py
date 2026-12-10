import io
import os
import re
import time

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from gtts import gTTS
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

NICE_NAMES = {
    "amount": "Amount",
    "hour_of_day": "Hour of day",
    "distance_from_home": "Distance from home",
    "distance_from_last_tx": "Distance from last tx",
    "ratio_to_median_purchase": "Ratio to median purchase",
    "used_chip": "Chip used",
    "used_pin": "PIN used",
    "online_order": "Online order",
}

DEFAULT_VALUES = {
    "amount": 100.0,
    "hour_of_day": 14,
    "distance_from_home": 5.0,
    "distance_from_last_tx": 1.0,
    "ratio_to_median_purchase": 1.0,
    "used_chip": 1,
    "used_pin": 1,
    "online_order": 0,
}

st.set_page_config(
    page_title="Smart Financial Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@200;300;600;800&display=swap');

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

.alert-fraud, .alert-safe, .alert-warn {
    font-family: 'Poppins', sans-serif !important;
    font-weight: 700;
    font-size: 1.25rem;
    padding: 0.9rem 1.2rem;
    border-radius: 12px;
    color: #ffffff;
    margin-bottom: 0.8rem;
}

.alert-fraud {
    background: linear-gradient(90deg, #7f1d1d, #dc2626);
    animation: sirenPulse 1.1s infinite;
}

.alert-safe {
    background: linear-gradient(90deg, #14532d, #16a34a);
}

.alert-warn {
    background: linear-gradient(90deg, #78350f, #d97706);
}

@keyframes sirenPulse {
    0%   { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.75); }
    70%  { box-shadow: 0 0 0 16px rgba(239, 68, 68, 0); }
    100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
}

@media (prefers-reduced-motion: reduce) {
    .alert-fraud { animation: none; }
}

.tx-card {
    border: 1px solid rgba(99, 102, 241, 0.4);
    background: rgba(99, 102, 241, 0.08);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
}
</style>
"""
st.markdown(CSS_STYLE, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Data + model
# ----------------------------------------------------------------------------
@st.cache_data
def load_dataset():
    if os.path.exists(CLEANED_DATA_PATH):
        return pd.read_csv(CLEANED_DATA_PATH)
    if os.path.exists(RAW_DATA_PATH):
        return pd.read_csv(RAW_DATA_PATH)
    return None


@st.cache_resource
def load_bundle():
    # Try the saved pkl first; if the sklearn version clashes, train a fresh model.
    try:
        if all(os.path.exists(p) for p in (MODEL_PATH, SCALER_PATH, FEATURES_PATH)):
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
        # Keep training light so it fits on free Streamlit Cloud memory.
        if len(X) > 60000:
            X = X.sample(60000, random_state=42)
            y = y.loc[X.index]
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
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_scaled, y)
    return {"model": model, "scaler": scaler, "features": FEATURE_COLS}


def predict(df, bundle, threshold):
    scaler = bundle["scaler"]
    features = bundle["features"]
    X = pd.DataFrame(scaler.transform(df[features]), columns=features, index=df.index)
    proba = bundle["model"].predict_proba(X)[:, 1]
    label = (proba >= threshold).astype(int)
    return proba, label


def get_baseline(df, features):
    """'Normal' value for every feature, used by the explainer."""
    if df is not None and all(f in df.columns for f in features):
        return df[features].median().to_dict()
    return {f: DEFAULT_VALUES[f] for f in features}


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


def feature_impact(data, bundle, baseline, threshold):
    """How much each factor pushes the risk up or down.

    For every feature we replace its value with a 'normal' value and see how
    much the fraud probability changes. Positive = that factor raises risk.
    """
    features = bundle["features"]
    rows = [dict(data)]
    for f in features:
        r = dict(data)
        r[f] = baseline[f]
        rows.append(r)
    proba, _ = predict(pd.DataFrame(rows), bundle, threshold)
    p0 = proba[0]
    impact = {f: float(p0 - proba[i + 1]) for i, f in enumerate(features)}
    return pd.Series(impact).sort_values()


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
def gauge_chart(p, threshold):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=p * 100,
            number={"suffix": "%"},
            title={"text": "Fraud Risk"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1e1b4b"},
                "steps": [
                    {"range": [0, 20], "color": "#22c55e"},
                    {"range": [20, 50], "color": "#facc15"},
                    {"range": [50, 80], "color": "#fb923c"},
                    {"range": [80, 100], "color": "#ef4444"},
                ],
                "threshold": {"line": {"color": "#ffffff", "width": 4}, "value": threshold * 100},
            },
        )
    )
    fig.update_layout(height=290, margin=dict(l=20, r=20, t=60, b=10))
    return fig


def impact_chart(impact):
    labels = [NICE_NAMES.get(f, f) for f in impact.index]
    values = [v * 100 for v in impact.values]
    colors = ["#ef4444" if v > 0 else "#22c55e" for v in values]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors))
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Change in fraud risk (percentage points)",
    )
    return fig


# ----------------------------------------------------------------------------
# Voice (Tamil + English)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def tts_bytes(text, lang):
    buf = io.BytesIO()
    gTTS(text=text, lang=lang).write_to_fp(buf)
    return buf.getvalue()


def speak(en_text, ta_text, force=False):
    """Play a voice message in the language chosen in the sidebar."""
    if not force and not st.session_state.get("voice_on", True):
        return
    mode = st.session_state.get("voice_lang", "English")
    try:
        if mode == "English":
            audio = tts_bytes(en_text, "en")
        elif mode == "தமிழ்":
            audio = tts_bytes(ta_text, "ta")
        else:
            audio = tts_bytes(en_text, "en") + tts_bytes(ta_text, "ta")
        st.audio(audio, format="audio/mp3", autoplay=True)
    except Exception:
        st.caption("🔇 Voice is not available right now (needs internet).")


# ----------------------------------------------------------------------------
# SMS / message scam scanner
# ----------------------------------------------------------------------------
SCAM_RULES = [
    (r"https?://|www\.|bit\.ly|tinyurl|\bt\.co\b", 25, "Contains a link, a common phishing trick."),
    (r"\botp\b|one.?time password|\bpin\b|\bcvv\b|password", 20, "Asks for OTP / PIN / CVV / password."),
    (r"\bkyc\b|pan card|aadhaar|aadhar|account.{0,25}(blocked|suspended|closed|deactivat)", 25,
     "Threatens account block or asks for KYC update."),
    (r"urgent|immediately|within 24|expire|last chance|act now|today only", 15,
     "Creates urgency to make you panic."),
    (r"lottery|winner|you have won|prize|congratulations|cashback|lakh|crore", 25,
     "Promises a prize, lottery or big money."),
    (r"instant loan|pre-?approved|loan approved|no documents", 10, "Offers an instant or pre-approved loan."),
    (r"collect request|scan.{0,10}qr|refund|upi", 10, "Mentions UPI / QR / refund, a common money-request trick."),
    (r"\b\d{10}\b", 5, "Asks you to call a phone number."),
    (r"ஓடிபி|பரிசு|லாட்டரி|கணக்கு.{0,10}(முடக்க|தடை)|கேஒய்சி", 25,
     "Tamil scam keywords found (OTP / prize / account block)."),
]

SAMPLE_MESSAGES = {
    "🏦 Fake KYC": "Dear customer, your bank account will be blocked today. Update KYC immediately: http://bit.ly/kyc-update-now",
    "🎁 Lottery": "Congratulations! You have won Rs 25 lakh in the lucky draw. Share your OTP to claim your prize now: http://claim-prize.in",
    "✅ Normal": "Your order #4821 has been delivered. Thank you for shopping with us.",
}


def scan_message(text):
    t = text.lower()
    score = 0
    reasons = []
    for pattern, points, reason in SCAM_RULES:
        if re.search(pattern, t):
            score += points
            reasons.append(reason)
    return min(score, 100), reasons


def set_sms_text(txt):
    st.session_state["sms_text"] = txt


# ----------------------------------------------------------------------------
# Fraud awareness content
# ----------------------------------------------------------------------------
TIPS = {
    "🔐 Never share OTP, PIN or CVV": (
        "Never share your OTP, PIN or CVV with anyone, even if they say they are from the bank.",
        "ஓடிபி, பின் அல்லது சிவிவி எண்ணை யாரிடமும் பகிர வேண்டாம். வங்கி அதிகாரி என்று சொன்னாலும் கூட.",
    ),
    "📲 UPI and QR tricks": (
        "To receive money you never need to enter your UPI PIN or scan a QR code.",
        "பணம் பெற யூபிஐ பின் உள்ளிடவோ, க்யூஆர் கோடு ஸ்கேன் செய்யவோ தேவையில்லை.",
    ),
    "🔗 Fake KYC links": (
        "Banks never ask for KYC updates through SMS links. Use the official app or visit your branch.",
        "வங்கிகள் எஸ்எம்எஸ் இணைப்பு மூலம் கேஒய்சி கேட்காது. அதிகாரப்பூர்வ செயலி அல்லது கிளையை அணுகவும்.",
    ),
    "🎁 Lottery and prize messages": (
        "Lottery or prize messages for contests you never joined are always scams.",
        "நீங்கள் பங்கேற்காத லாட்டரி அல்லது பரிசு செய்திகள் எப்போதும் மோசடிதான்.",
    ),
    "💸 Instant loan apps": (
        "Avoid instant loan apps that ask for access to your contacts and gallery.",
        "தொடர்புகள் மற்றும் கேலரி அனுமதி கேட்கும் உடனடி கடன் செயலிகளை தவிர்க்கவும்.",
    ),
    "🎥 'Digital arrest' calls": (
        "No police or government agency arrests anyone over a phone or video call, or asks for money to settle a case. Hang up and call 1930.",
        "எந்த காவல் துறையோ அரசு அமைப்போ தொலைபேசி அல்லது வீடியோ அழைப்பில் கைது செய்யாது, பணமும் கேட்காது. அழைப்பை துண்டித்து 1930 ஐ அழைக்கவும்.",
    ),
    "📞 If you are cheated": (
        "If you are cheated online, call 1930, the national cyber crime helpline, immediately.",
        "ஆன்லைனில் மோசடி நடந்தால் உடனே 1930 என்ற சைபர் குற்ற உதவி எண்ணை அழைக்கவும்.",
    ),
}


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


def get_target_and_amount_cols(df):
    target_col = "fraud" if "fraud" in df.columns else "Class"
    amount_col = "amount" if "amount" in df.columns else "Amount"
    return target_col, amount_col


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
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

    target_col, amount_col = get_target_and_amount_cols(df)

    total = len(df)
    frauds = int(df[target_col].sum())
    fraud_amt = df[df[target_col] == 1][amount_col].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💳 Total Transactions", f"{total:,}")
    c2.metric("🚨 Fraud Cases", f"{frauds:,}")
    c3.metric("📉 Fraud Rate", f"{frauds / total * 100:.2f}%")
    c4.metric("💰 Fraud Volume", f"${fraud_amt:,.2f}")

    st.divider()
    st.subheader("🧭 What you can do here")
    f1, f2, f3 = st.columns(3)
    f1.markdown("**🔍 Single Transaction**  \nRisk gauge, AI explanation and a Tamil / English voice alert.")
    f2.markdown("**📱 SMS Scam Detector**  \nPaste any message and check if it looks like a scam.")
    f3.markdown("**🎮 Beat the AI**  \nCan you spot fraud better than the model?")
    f4, f5, f6 = st.columns(3)
    f4.markdown("**📡 Live Monitor**  \nWatch transactions stream in and get flagged.")
    f5.markdown("**🛡️ Fraud Awareness**  \nSafety tips you can listen to in Tamil and English.")
    f6.markdown("**📂 Batch Prediction**  \nScreen a whole CSV and download an audit report.")

    st.divider()
    st.subheader("📋 Recent Transaction Records")
    st.dataframe(df.head(10))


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
        if c1.button("🎲 Load Normal Sample"):
            if (df[target_col] == 0).any():
                st.session_state["row"] = df[df[target_col] == 0].sample(1).iloc[0]
        if c2.button("⚠️ Load Fraud Sample"):
            if (df[target_col] == 1).any():
                st.session_state["row"] = df[df[target_col] == 1].sample(1).iloc[0]
        if c3.button("🧹 Reset Fields"):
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

    if st.button("🚀 Analyze Transaction", type="primary"):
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
        is_fraud = int(label[0]) == 1
        reasons = explain_transaction(data)
        pct = int(round(p * 100))

        st.divider()
        left, right = st.columns((1.2, 1))
        with left:
            if is_fraud:
                st.markdown(f'<div class="alert-fraud">🚨 FRAUD DETECTED · {p:.1%} risk</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="alert-safe">✅ LEGITIMATE TRANSACTION · {p:.1%} risk</div>', unsafe_allow_html=True)
            st.plotly_chart(gauge_chart(p, threshold))
            st.write(f"**Status:** {risk_level(p)}")

        with right:
            st.markdown("#### 🧠 AI Risk Factors")
            if reasons:
                for r in reasons:
                    st.markdown(f"- ⚠️ {r}")
            else:
                st.markdown("- ✅ Normal transaction behavior.")

        st.subheader("🔬 Why did the AI decide this?")
        st.caption(
            "Each bar shows how much the fraud risk changes if that factor were normal. "
            "Red bars push the risk up, green bars pull it down."
        )
        baseline = get_baseline(df, features)
        impact = feature_impact(data, bundle, baseline, threshold)
        st.plotly_chart(impact_chart(impact))

        if is_fraud:
            speak(
                f"Warning! This transaction has {pct} percent fraud risk. Please verify immediately.",
                f"எச்சரிக்கை! இந்த பரிவர்த்தனையில் {pct} சதவீதம் மோசடி அபாயம் உள்ளது. உடனடியாக சரிபார்க்கவும்.",
            )
        else:
            speak(
                f"This transaction looks safe. The risk is only {pct} percent.",
                f"இந்த பரிவர்த்தனை பாதுகாப்பானது. அபாயம் {pct} சதவீதம் மட்டுமே.",
            )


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

    st.dataframe(result.sort_values("Fraud_Probability", ascending=False))
    st.download_button(
        "⬇️ Download Audit Report (CSV)",
        result.to_csv(index=False).encode("utf-8"),
        file_name="fraud_audit_report.csv",
        mime="text/csv",
        type="primary",
    )

    speak(
        f"Screening complete. {n_fraud} of {len(result)} transactions were flagged as fraud.",
        f"சோதனை முடிந்தது. {len(result)} பரிவர்த்தனைகளில் {n_fraud} மோசடியாக கண்டறியப்பட்டன.",
    )


def page_sms():
    st.markdown(
        '<span class="page-title-thin">SMS & Message </span>'
        '<span class="page-title-thick">SCAM DETECTOR</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Paste a message you received. This is a rule-based scan for common scam patterns, "
        "so treat the result as a warning sign and not as a final verdict."
    )

    st.write("Try an example:")
    cols = st.columns(len(SAMPLE_MESSAGES))
    for col, (label, txt) in zip(cols, SAMPLE_MESSAGES.items()):
        col.button(label, on_click=set_sms_text, args=(txt,))

    text = st.text_area("Message text", key="sms_text", height=150, placeholder="Paste the SMS / WhatsApp message here...")

    if st.button("🔎 Scan Message", type="primary"):
        if not text.strip():
            st.warning("Paste a message first.")
            return
        score, reasons = scan_message(text)

        left, right = st.columns((1, 1.2))
        with left:
            if score >= 60:
                st.markdown(f'<div class="alert-fraud">🚨 LIKELY SCAM · {score}/100</div>', unsafe_allow_html=True)
            elif score >= 30:
                st.markdown(f'<div class="alert-warn">⚠️ SUSPICIOUS · {score}/100</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="alert-safe">✅ LOOKS OK · {score}/100</div>', unsafe_allow_html=True)
            st.plotly_chart(gauge_chart(score / 100, 0.6))
        with right:
            st.markdown("#### 🧠 Why this score?")
            if reasons:
                for r in reasons:
                    st.markdown(f"- ⚠️ {r}")
            else:
                st.markdown("- ✅ No common scam patterns found.")
            st.markdown("#### 🛡️ What to do")
            if score >= 30:
                st.markdown(
                    "- Do not click any link or share OTP / PIN.\n"
                    "- Call your bank on its official number.\n"
                    "- Report cyber fraud on **1930** or cybercrime.gov.in."
                )
            else:
                st.markdown("- Stay careful. Never share OTP or PIN with anyone.")

        if score >= 60:
            speak(
                "Warning! This message is very likely a scam. Do not click the link or share your OTP.",
                "எச்சரிக்கை! இந்த செய்தி மோசடியாக இருக்க வாய்ப்பு அதிகம். இணைப்பை கிளிக் செய்யவோ, ஓடிபி பகிரவோ வேண்டாம்.",
            )
        elif score >= 30:
            speak(
                "This message looks suspicious. Please be careful.",
                "இந்த செய்தி சந்தேகத்திற்குரியது. கவனமாக இருக்கவும்.",
            )
        else:
            speak(
                "This message looks fine, but always stay careful.",
                "இந்த செய்தி பாதுகாப்பாகத் தெரிகிறது, ஆனாலும் கவனமாக இருக்கவும்.",
            )


def page_game(bundle, df, threshold):
    st.markdown(
        '<span class="page-title-thin">Can You </span>'
        '<span class="page-title-thick">BEAT THE AI?</span>',
        unsafe_allow_html=True,
    )
    features = bundle["features"]
    if df is None or not all(f in df.columns for f in features):
        st.warning("Dataset with labelled transactions is needed for this game.")
        return

    target_col, _ = get_target_and_amount_cols(df)
    rounds = 6

    if st.button("🎮 Start New Game", type="primary"):
        fraud_df = df[df[target_col] == 1]
        legit_df = df[df[target_col] == 0]
        n_fraud = min(rounds // 2, len(fraud_df))
        n_legit = min(rounds - n_fraud, len(legit_df))
        picked = pd.concat([fraud_df.sample(n_fraud), legit_df.sample(n_legit)])
        picked = picked.sample(frac=1).reset_index(drop=True)
        st.session_state["game"] = {"rows": picked, "i": 0, "user": 0, "ai": 0, "answered": None}

    g = st.session_state.get("game")
    if g is None:
        st.info("Press **Start New Game**. You will see 6 transactions. Decide which ones are fraud, then see how the AI did.")
        return

    rows = g["rows"]
    i = g["i"]

    if i >= len(rows):
        st.subheader("🏁 Game Over")
        c1, c2 = st.columns(2)
        c1.metric("🧑 Your score", f"{g['user']} / {len(rows)}")
        c2.metric("🤖 AI score", f"{g['ai']} / {len(rows)}")
        if g["user"] > g["ai"]:
            st.success("You beat the AI! 🎉")
            speak("Amazing! You beat the AI.", "அருமை! நீங்கள் ஏஐயை வென்றுவிட்டீர்கள்.")
        elif g["user"] == g["ai"]:
            st.info("It's a tie. Play again to break it.")
            speak("It is a tie. Play again.", "சமநிலை. மீண்டும் விளையாடுங்கள்.")
        else:
            st.error("The AI wins this time. Try again!")
            speak("The AI wins this time. Try again.", "இந்த முறை ஏஐ வென்றது. மீண்டும் முயற்சி செய்யுங்கள்.")
        return

    row = rows.iloc[i]
    st.progress(i / len(rows), text=f"Round {i + 1} of {len(rows)}   |   You: {g['user']}   AI: {g['ai']}")

    st.markdown('<div class="tx-card">', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Amount", f"${row['amount']:,.2f}")
    c2.metric("Hour", f"{int(row['hour_of_day'])}:00")
    c3.metric("From home", f"{row['distance_from_home']:.1f} km")
    c4.metric("From last tx", f"{row['distance_from_last_tx']:.1f} km")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Ratio to median", f"{row['ratio_to_median_purchase']:.1f}x")
    c6.metric("Chip", "Yes" if int(row["used_chip"]) == 1 else "No")
    c7.metric("PIN", "Yes" if int(row["used_pin"]) == 1 else "No")
    c8.metric("Online", "Yes" if int(row["online_order"]) == 1 else "No")
    st.markdown("</div>", unsafe_allow_html=True)

    ans = g["answered"]
    if ans is None:
        b1, b2 = st.columns(2)
        guess = None
        if b1.button("🚨 It's Fraud", key=f"fraud_{i}"):
            guess = 1
        if b2.button("✅ It's Safe", key=f"safe_{i}"):
            guess = 0
        if guess is not None:
            truth = int(row[target_col])
            _, ai_label = predict(pd.DataFrame([{f: row[f] for f in features}]), bundle, threshold)
            ai_guess = int(ai_label[0])
            g["user"] += int(guess == truth)
            g["ai"] += int(ai_guess == truth)
            g["answered"] = {"guess": guess, "ai": ai_guess, "truth": truth}
            st.rerun()
    else:
        truth_txt = "FRAUD 🚨" if ans["truth"] == 1 else "SAFE ✅"
        you_ok = ans["guess"] == ans["truth"]
        ai_ok = ans["ai"] == ans["truth"]
        st.markdown(f"**Real answer: {truth_txt}**")
        st.write(f"🧑 You said **{'Fraud' if ans['guess'] == 1 else 'Safe'}** → {'✅ correct' if you_ok else '❌ wrong'}")
        st.write(f"🤖 AI said **{'Fraud' if ans['ai'] == 1 else 'Safe'}** → {'✅ correct' if ai_ok else '❌ wrong'}")
        label = "Next round ▶️" if i + 1 < len(rows) else "See final score 🏁"
        if st.button(label, type="primary"):
            g["i"] += 1
            g["answered"] = None
            st.rerun()


def page_live(bundle, df, threshold):
    st.markdown(
        '<span class="page-title-thin">Live Transaction </span>'
        '<span class="page-title-thick">MONITOR</span>',
        unsafe_allow_html=True,
    )
    features = bundle["features"]
    if df is None or not all(f in df.columns for f in features):
        st.warning("Dataset not found, so there is nothing to stream.")
        return

    n = st.slider("How many transactions to stream", 5, 30, 12)
    if not st.button("▶️ Start Live Monitoring", type="primary"):
        st.info("Press start to watch transactions arrive one by one and get scored in real time.")
        return

    target_col, _ = get_target_and_amount_cols(df)
    # Mix in some fraud so the demo is interesting.
    fraud_df = df[df[target_col] == 1]
    legit_df = df[df[target_col] == 0]
    n_fraud = min(max(1, n // 4), len(fraud_df))
    sample = pd.concat([fraud_df.sample(n_fraud), legit_df.sample(min(n - n_fraud, len(legit_df)))])
    sample = sample.sample(frac=1).reset_index(drop=True)

    m1, m2, m3, m4 = st.columns(4)
    total_ph, fraud_ph, safe_ph, saved_ph = m1.empty(), m2.empty(), m3.empty(), m4.empty()
    banner_ph = st.empty()
    table_ph = st.empty()

    total = fraud_count = 0
    saved = 0.0
    log = []

    for _, row in sample.iterrows():
        data = {f: row[f] for f in features}
        proba, label = predict(pd.DataFrame([data]), bundle, threshold)
        p, is_fraud = float(proba[0]), int(label[0]) == 1
        total += 1
        if is_fraud:
            fraud_count += 1
            saved += float(row["amount"]) if "amount" in row else 0.0
            banner_ph.markdown(
                f'<div class="alert-fraud">🚨 FRAUD BLOCKED · ${row["amount"]:,.2f} · {p:.0%} risk</div>',
                unsafe_allow_html=True,
            )
        else:
            banner_ph.markdown(
                f'<div class="alert-safe">✅ Approved · ${row["amount"]:,.2f} · {p:.0%} risk</div>',
                unsafe_allow_html=True,
            )

        log.insert(0, {
            "#": total,
            "Amount": round(float(row["amount"]), 2),
            "Hour": int(row["hour_of_day"]),
            "Risk": f"{p:.0%}",
            "Decision": "🚨 Blocked" if is_fraud else "✅ Approved",
        })
        total_ph.metric("📄 Processed", total)
        fraud_ph.metric("🚨 Fraud blocked", fraud_count)
        safe_ph.metric("✅ Approved", total - fraud_count)
        saved_ph.metric("💰 Money saved", f"${saved:,.2f}")
        table_ph.dataframe(pd.DataFrame(log[:8]))
        time.sleep(0.7)

    st.success(f"Monitoring finished. {fraud_count} fraud transactions blocked out of {total}.")
    speak(
        f"Monitoring finished. {fraud_count} fraud transactions were blocked.",
        f"கண்காணிப்பு முடிந்தது. {fraud_count} மோசடி பரிவர்த்தனைகள் தடுக்கப்பட்டன.",
    )


HELPLINES = [
    (
        "📞 1930",
        "National Cyber Crime Helpline",
        "Report online financial fraud (UPI, card, net banking) as soon as it happens.",
        "tel:1930",
        "Call 1930",
    ),
    (
        "🌐 cybercrime.gov.in",
        "National Cyber Crime Reporting Portal",
        "File a full online complaint for any cyber crime. Keep your screenshots ready.",
        "https://cybercrime.gov.in",
        "Open portal",
    ),
    (
        "📵 Chakshu (Sanchar Saathi)",
        "Report scam calls, SMS and WhatsApp",
        "Run by the Department of Telecommunications. Report suspicious messages and calls you received.",
        "https://sancharsaathi.gov.in/sfc/",
        "Open Chakshu",
    ),
    (
        "🏦 RBI helpline 14448",
        "Complaints against banks",
        "Guidance on bank complaints, weekdays 8 AM to 10 PM. Complaints are filed online at cms.rbi.org.in, not by phone.",
        "https://cms.rbi.org.in",
        "Open RBI complaint portal",
    ),
    (
        "🚓 112",
        "Emergency number",
        "Use this if you feel threatened or in immediate danger.",
        "tel:112",
        "Call 112",
    ),
]

HELP_VOICE_EN = (
    "If you lost money to an online fraud, call one nine three zero immediately. "
    "Then call your bank to block your card or UPI, and file a complaint at cybercrime dot gov dot in. "
    "Do not delete any messages or screenshots."
)
HELP_VOICE_TA = (
    "ஆன்லைன் மோசடியில் பணம் இழந்தால் உடனே 1930 எண்ணை அழைக்கவும். "
    "பிறகு வங்கியை அழைத்து உங்கள் கார்டு அல்லது யூபிஐயை முடக்கவும். "
    "சைபர் கிரைம் இணையதளத்தில் புகார் பதிவு செய்யவும். எந்த செய்தியையும் ஸ்கிரீன்ஷாட்டையும் அழிக்க வேண்டாம்."
)


def page_awareness():
    st.markdown(
        '<span class="page-title-thin">Fraud Awareness & </span>'
        '<span class="page-title-thick">HELPLINES</span>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="alert-fraud">🚨 Lost money to an online fraud? Call 1930 right now. Every minute counts.</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "1930 is India's national helpline for reporting financial cyber fraud. "
        "Reporting quickly gives the police and your bank the best chance to stop the money from moving further."
    )

    cta1, cta2, cta3 = st.columns(3)
    cta1.markdown("### [📞 Call 1930](tel:1930)")
    cta2.link_button("🌐 File complaint online", "https://cybercrime.gov.in")
    if cta3.button("🔊 Listen to emergency steps"):
        speak(HELP_VOICE_EN, HELP_VOICE_TA, force=True)

    st.divider()
    st.subheader("📋 What to do in the first hour")
    st.markdown(
        "1. **Call 1930** and tell them your bank, the amount, the time and the transaction ID.\n"
        "2. **Call your bank** and ask them to block your card, UPI and net banking. "
        "Use the number printed on the back of your card or inside the official bank app, "
        "not a number from a search result or from the scammer.\n"
        "3. **Do not delete anything.** Keep SMS, call logs, screenshots, UPI IDs and phone numbers as evidence.\n"
        "4. **File a complaint** at cybercrime.gov.in with the acknowledgement you got from 1930.\n"
        "5. **Write to your bank** about the unauthorised transaction. If the bank does not reply "
        "in 30 days or you are not satisfied, complain at cms.rbi.org.in (RBI Ombudsman, free)."
    )

    st.divider()
    st.subheader("☎️ Important helplines and portals")
    cols = st.columns(2)
    for i, (number, name, desc, url, label) in enumerate(HELPLINES):
        with cols[i % 2]:
            st.markdown(
                f'<div class="tx-card"><b>{number}</b><br>{name}<br><small>{desc}</small></div>',
                unsafe_allow_html=True,
            )
            if url.startswith("tel:"):
                st.markdown(f"[📞 {label}]({url})")
            else:
                st.link_button(f"🌐 {label}", url)

    st.info(
        "Always use official numbers. Fake bank helpline numbers often appear in Google results. "
        "Check the number on your card, passbook or the bank's official app."
    )
    st.caption("Helpline details can change. Confirm them on cybercrime.gov.in, rbi.org.in and sancharsaathi.gov.in.")

    st.divider()
    st.subheader("🛡️ Know the common scams")
    st.caption("Tap a tip, then press Listen to hear it in the language chosen in the sidebar.")
    for title, (en, ta) in TIPS.items():
        with st.expander(title):
            st.write(en)
            st.write(ta)
            if st.button("🔊 Listen", key=f"listen_{title}"):
                speak(en, ta, force=True)


def page_insights(df):
    st.markdown(
        '<span class="page-title-thin">Fraud Analytics & </span>'
        '<span class="page-title-thick">DATA INSIGHTS</span>',
        unsafe_allow_html=True,
    )
    if df is None:
        st.warning("Dataset not found.")
        return

    target_col, amount_col = get_target_and_amount_cols(df)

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
    st.caption(f"Showing the first 1,000 of {len(df):,} rows.")
    st.dataframe(df.head(1000))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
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
        (
            "Home Overview",
            "Single Transaction",
            "Batch Prediction",
            "SMS Scam Detector",
            "Beat the AI",
            "Live Monitor",
            "Fraud Awareness",
            "Data Insights",
        ),
    )

    st.sidebar.divider()
    st.sidebar.markdown("**🔊 Voice Assistant**")
    st.sidebar.toggle("Voice alerts ON", value=True, key="voice_on")
    st.sidebar.radio("Voice language", ("English", "தமிழ்", "Both"), key="voice_lang")

    st.sidebar.divider()
    threshold = st.sidebar.slider("🎚️ Fraud Threshold", 0.10, 0.95, 0.50, 0.05)
    st.sidebar.caption("Developed by Vimala • ML & Streamlit")

    if page == "Home Overview":
        page_home(df)
    elif page == "Single Transaction":
        page_single(bundle, df, threshold)
    elif page == "Batch Prediction":
        page_batch(bundle, threshold)
    elif page == "SMS Scam Detector":
        page_sms()
    elif page == "Beat the AI":
        page_game(bundle, df, threshold)
    elif page == "Live Monitor":
        page_live(bundle, df, threshold)
    elif page == "Fraud Awareness":
        page_awareness()
    elif page == "Data Insights":
        page_insights(df)


if __name__ == "__main__":
    main()
