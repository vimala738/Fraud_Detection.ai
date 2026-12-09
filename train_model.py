import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def generate_synthetic_fraud_data(n_samples=10000):
    np.random.seed(42)

    n_fraud = int(n_samples * 0.03)
    n_normal = n_samples - n_fraud

    normal_data = {
        'amount': np.random.exponential(scale=75, size=n_normal),
        'hour_of_day': np.random.choice(range(7, 23), size=n_normal),
        'distance_from_home': np.random.exponential(scale=10, size=n_normal),
        'distance_from_last_tx': np.random.exponential(scale=5, size=n_normal),
        'ratio_to_median_purchase': np.random.normal(loc=1.0, scale=0.3, size=n_normal),
        'used_chip': np.random.choice([0, 1], p=[0.2, 0.8], size=n_normal),
        'used_pin': np.random.choice([0, 1], p=[0.3, 0.7], size=n_normal),
        'online_order': np.random.choice([0, 1], p=[0.6, 0.4], size=n_normal),
        'is_fraud': np.zeros(n_normal, dtype=int),
    }

    fraud_data = {
        'amount': np.random.exponential(scale=350, size=n_fraud) + 100,
        'hour_of_day': np.random.choice([0, 1, 2, 3, 4, 23], size=n_fraud),
        'distance_from_home': np.random.exponential(scale=120, size=n_fraud),
        'distance_from_last_tx': np.random.exponential(scale=80, size=n_fraud),
        'ratio_to_median_purchase': np.random.normal(loc=3.5, scale=1.2, size=n_fraud),
        'used_chip': np.random.choice([0, 1], p=[0.8, 0.2], size=n_fraud),
        'used_pin': np.random.choice([0, 1], p=[0.95, 0.05], size=n_fraud),
        'online_order': np.random.choice([0, 1], p=[0.1, 0.9], size=n_fraud),
        'is_fraud': np.ones(n_fraud, dtype=int),
    }

    df_normal = pd.DataFrame(normal_data)
    df_fraud = pd.DataFrame(fraud_data)

    df = (
        pd.concat([df_normal, df_fraud], ignore_index=True)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )
    return df

def train():
    print('Loading dataset...')
    df = generate_synthetic_fraud_data(n_samples=15000)

    X = df.drop('is_fraud', axis=1)
    y = df['is_fraud']

    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print('Training Random Forest Fraud Detection Model...')
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    print('\n--- Model Evaluation ---')
    print('Confusion Matrix:')
    print(confusion_matrix(y_test, y_pred))
    print('\nClassification Report:')
    print(classification_report(y_test, y_pred))
    print(f'ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}')

    joblib.dump(model, 'fraud_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(feature_columns, 'features.pkl')
    print("\nSaved 'fraud_model.pkl', 'scaler.pkl', and 'features.pkl' successfully!")

if __name__ == '__main__':
    train()
