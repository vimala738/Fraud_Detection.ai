import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

def clean_fraud_data(
    input_path='dataset/creditcard.csv',
    output_path='dataset/cleaned_creditcard.csv',
):
    print('--- Starting Data Cleaning Process ---')

    # 1. Load Dataset (checks if creditcard.csv exists)
    if os.path.exists(input_path):
        print(f'Loading dataset from {input_path}...')
        df = pd.read_csv(input_path)
    else:
        print(
            f"'{input_path}' not found. Generating sample data for cleaning demo..."
        )
        np.random.seed(42)
        df = pd.DataFrame({
            'Time': np.random.randint(0, 172800, 5000),
            'Amount': np.random.exponential(80, 5000),
            'Class': np.random.choice([0, 1], p=[0.98, 0.02], size=5000),
        })
        # Inject a few missing values & duplicates to demonstrate cleaning
        df.loc[0:10, 'Amount'] = np.nan
        df = pd.concat([df, df.iloc[0:15]], ignore_index=True)

    print(f'Initial dataset shape: {df.shape}')

    # 2. Check and Handle Missing Values
    missing_count = df.isnull().sum().sum()
    print(f'Total missing values found: {missing_count}')
    if missing_count > 0:
        # Fill numerical columns with median (robust against outliers)
        df.fillna(df.median(numeric_only=True), inplace=True)
        print('Missing values filled using column medians.')

    # 3. Remove Duplicate Rows
    duplicates_count = df.duplicated().sum()
    print(f'Duplicate rows found: {duplicates_count}')
    if duplicates_count > 0:
        df.drop_duplicates(inplace=True)
        df.reset_index(drop=True, inplace=True)
        print('Duplicate rows removed.')

    # 4. Feature Engineering & Scaling (if 'Amount' or 'Time' columns exist)
    scaler = RobustScaler()

    if 'Amount' in df.columns:
        # Cap extreme outliers at 99th percentile
        upper_limit = df['Amount'].quantile(0.99)
        df['Amount'] = np.where(
            df['Amount'] > upper_limit, upper_limit, df['Amount']
        )
        df['Scaled_Amount'] = scaler.fit_transform(
            df['Amount'].values.reshape(-1, 1)
        )

    if 'Time' in df.columns:
        # Convert seconds into Hour of the Day (0-23)
        df['Hour_of_Day'] = (df['Time'] // 3600) % 24
        df['Scaled_Time'] = scaler.fit_transform(
            df['Time'].values.reshape(-1, 1)
        )

    # 5. Summary & Save Cleaned Dataset
    target_col = (
        'Class'
        if 'Class' in df.columns
        else ('is_fraud' if 'is_fraud' in df.columns else None)
    )
    if target_col:
        fraud_count = df[target_col].sum()
        normal_count = len(df) - fraud_count
        print(
            f'Class Distribution -> Normal: {normal_count}, Fraud: {fraud_count}'
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f'Cleaned dataset shape: {df.shape}')
    print(f"Cleaned data successfully saved to '{output_path}'!")

if __name__ == '__main__':
    clean_fraud_data()
