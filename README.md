## 🌐 Live Demo App
👉 **[Click Here to Open Smart Financial Fraud Detection App](https://frauddetectionai-kfhnqhvgidlvkntb9xkpc6.streamlit.app/)**


# 🛡️ Smart Financial Fraud Detection System

A Machine Learning-powered web application built with **Python** and **Streamlit** to detect fraudulent financial transactions in real time.

## 🚀 Features
- **Real-Time Fraud Prediction:** Predicts whether a transaction is legitimate or fraudulent using a trained ML model.
- **Data Cleaning & Preprocessing:** Automated pipeline (`data_cleaning.py`) for scaling and preparing transaction data.
- **Interactive Visualizations:** Visual analytics (`visualization.py`) to explore transaction patterns and fraud distributions.
- **User-Friendly Interface:** Built with Streamlit (`app.py`) for easy single-transaction or batch testing.

## 📁 Project Structure
- `app.py` – Main Streamlit web application.
- `train_model.py` – Script to train and save the ML model, scaler, and feature list.
- `data_cleaning.py` – Data preprocessing and cleaning module.
- `visualization.py` – Charts and data visualization module.
- `fraud_model.pkl` – Saved machine learning model.
- `scaler.pkl` – Saved feature scaler.
- `features.pkl` – Saved feature column names.

## 🛠️ How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd Fraud_Detection.ai
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   python -m streamlit run app.py
   ```
