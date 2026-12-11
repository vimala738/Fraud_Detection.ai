# 💳 Fraud Detection AI

A machine learning web application that detects fraudulent credit card transactions in real time. Built with **Python**, **Scikit-learn**, and **Streamlit**.

## 🌐 Live Demo

👉 **[Click here to open the project](https://github.com/vimala738/Fraud_Detection.ai/tree/main)**

---

## 📌 Overview

Credit card fraud causes huge financial losses every year. This project trains a machine learning model on historical transaction data to classify each transaction as **Legitimate** or **Fraudulent**, and provides an easy-to-use Streamlit web interface to test predictions and explore the data visually.

---

## ✨ Features

- 🔍 Real-time fraud prediction for a transaction
- 🧹 Automated data cleaning and preprocessing
- 📊 Interactive charts and data visualizations
- 🤖 Pre-trained ML model, ready to use (no retraining needed)
- ⚖️ Handles the imbalanced dataset (very few fraud cases)
- 🌐 Simple, user-friendly web interface

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.9+ |
| Web App | Streamlit |
| ML | Scikit-learn |
| Data Handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn / Plotly |
| Model Storage | Pickle / Joblib |

---

## 📂 Dataset

- **File:** `creditcard.csv` (raw) and `cleaned_creditcard.csv` (after preprocessing)
- Contains anonymized credit card transactions.
- **Columns:** `Time`, `V1`–`V28` (anonymized PCA features), `Amount`, and `Class`
- **Target:** `Class` → `0` = Legitimate, `1` = Fraud
- The dataset is highly imbalanced: fraud cases are a tiny fraction of all transactions.

---

## 🔄 Project Workflow

```
Raw Data → Data Cleaning → Feature Scaling → Model Training → Save Model → Streamlit App → Prediction
```

1. **Data Cleaning** – remove duplicates, handle missing values (`data_cleaning.py`)
2. **Scaling** – normalize features using a scaler (`scaler.pkl`)
3. **Training** – train and evaluate the model (`train_model.py`)
4. **Saving** – store the model, scaler, and feature list as `.pkl` files
5. **Deployment** – load them in the Streamlit app for live predictions (`app.py`)

---

## 📁 Project Structure

```
Fraud_Detection.ai/
│
├── .streamlit/            # Streamlit configuration
├── app.py                 # Main Streamlit web application
├── train_model.py         # Script to train and save the ML model, scaler, and feature list
├── data_cleaning.py       # Data preprocessing and cleaning module
├── visualization.py       # Charts and data visualization module
├── fraud_model.pkl        # Saved machine learning model
├── scaler.pkl             # Saved feature scaler
├── features.pkl           # Saved feature column names
├── creditcard.csv         # Original dataset
├── cleaned_creditcard.csv # Cleaned dataset
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

### File Descriptions

- `app.py` – Main Streamlit web application.
- `train_model.py` – Script to train and save the ML model, scaler, and feature list.
- `data_cleaning.py` – Data preprocessing and cleaning module.
- `visualization.py` – Charts and data visualization module.
- `fraud_model.pkl` – Saved machine learning model.
- `scaler.pkl` – Saved feature scaler.
- `features.pkl` – Saved feature column names.

---

## 🚀 How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/vimala738/Fraud_Detection.ai.git
cd Fraud_Detection.ai
```

### 2. (Optional) Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac / Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Retrain the model

```bash
python train_model.py
```

### 5. Run the Streamlit app

```bash
python -m streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 🖥️ How to Use the App

1. Open the app in your browser.
2. Enter the transaction details (or upload data).
3. Click **Predict**.
4. The app shows whether the transaction is **✅ Legitimate** or **🚨 Fraudulent**.
5. Explore the visualization section to understand fraud patterns in the data.

---

## 📈 Model Performance

> Replace these with your actual results from `train_model.py`.

| Metric | Score |
|--------|-------|
| Accuracy | XX% |
| Precision | XX% |
| Recall | XX% |
| F1-Score | XX% |

Because the data is imbalanced, **Recall** and **F1-Score** are more important than accuracy alone.

---

## 🔮 Future Improvements

- Add more models (Random Forest, XGBoost, Neural Networks) and compare them
- Use SMOTE or other techniques for better class balancing
- Upload a CSV file for batch predictions
- Add user login and transaction history
- Deploy on Streamlit Community Cloud or Hugging Face Spaces
- Add real-time alerts (email / SMS) for suspicious transactions

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a new branch (`git checkout -b feature-name`)
3. Commit your changes (`git commit -m "Add feature"`)
4. Push to the branch (`git push origin feature-name`)
5. Open a Pull Request

---

⭐ If you like this project, give it a star!
