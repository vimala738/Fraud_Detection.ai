import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def create_visualizations(
    data_path='dataset/cleaned_creditcard.csv', output_dir='plots'
):
    print('--- Starting Fraud Data Visualization ---')

    # Set clean visual style
    sns.set_theme(style='whitegrid')
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Cleaned Dataset (with fallback)
    if os.path.exists(data_path):
        print(f'Loading cleaned dataset from {data_path}...')
        df = pd.read_csv(data_path)
    elif os.path.exists('dataset/creditcard.csv'):
        print('Loading raw dataset from dataset/creditcard.csv...')
        df = pd.read_csv('dataset/creditcard.csv')
    else:
        print('Dataset not found. Generating sample data for visualization...')
        np.random.seed(42)
        df = pd.DataFrame({
            'Time': np.random.randint(0, 172800, 5000),
            'Amount': np.random.exponential(80, 5000),
            'Class': np.random.choice([0, 1], p=[0.98, 0.02], size=5000),
        })

    # Identify target column ('Class' or 'is_fraud')
    target_col = 'Class' if 'Class' in df.columns else 'is_fraud'

    # Ensure Hour_of_Day exists for time-based plotting
    if 'Hour_of_Day' not in df.columns and 'Time' in df.columns:
        df['Hour_of_Day'] = (df['Time'] // 3600) % 24

    # ---------------------------------------------------------
    # PLOT 1: Fraud vs Normal Transaction Distribution
    # ---------------------------------------------------------
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(
        x=target_col,
        data=df,
        hue=target_col,
        palette=['#2ecc71', '#e74c3c'],
        legend=False,
    )
    plt.title(
        'Normal (0) vs Fraudulent (1) Transactions',
        fontsize=14,
        fontweight='bold',
    )
    plt.xlabel('Transaction Class (0 = Normal, 1 = Fraud)', fontsize=12)
    plt.ylabel('Number of Transactions', fontsize=12)

    for p in ax.patches:
        ax.annotate(
            f'{int(p.get_height()):,}',
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha='center',
            va='bottom',
            fontsize=11,
            fontweight='bold',
        )

    plt.tight_layout()
    plt.savefig(f'{output_dir}/1_class_distribution.png', dpi=300)
    plt.close()
    print('Saved: 1_class_distribution.png')

    # ---------------------------------------------------------
    # PLOT 2: Transaction Amount Distribution (Normal vs Fraud)
    # ---------------------------------------------------------
    if 'Amount' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.boxplot(
            x=target_col,
            y='Amount',
            data=df,
            hue=target_col,
            palette=['#3498db', '#e74c3c'],
            legend=False,
        )
        plt.title(
            'Transaction Amount Comparison: Normal vs Fraud',
            fontsize=14,
            fontweight='bold',
        )
        plt.xlabel('Transaction Class (0 = Normal, 1 = Fraud)', fontsize=12)
        plt.ylabel('Transaction Amount', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/2_amount_comparison.png', dpi=300)
        plt.close()
        print('Saved: 2_amount_comparison.png')

    # ---------------------------------------------------------
    # PLOT 3: Fraudulent Transactions by Hour of Day
    # ---------------------------------------------------------
    if 'Hour_of_Day' in df.columns:
        fraud_df = df[df[target_col] == 1]
        plt.figure(figsize=(10, 5))
        sns.histplot(
            fraud_df['Hour_of_Day'], bins=24, kde=True, color='#e74c3c'
        )
        plt.title(
            'Fraudulent Transactions by Hour of Day',
            fontsize=14,
            fontweight='bold',
        )
        plt.xlabel('Hour of Day (0 - 23)', fontsize=12)
        plt.ylabel('Fraud Count', fontsize=12)
        plt.xticks(range(0, 24))
        plt.tight_layout()
        plt.savefig(f'{output_dir}/3_fraud_by_hour.png', dpi=300)
        plt.close()
        print('Saved: 3_fraud_by_hour.png')

    # ---------------------------------------------------------
    # PLOT 4: Top Correlated Features Heatmap
    # ---------------------------------------------------------
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    # Select top 12 features most correlated with the target
    top_corr_cols = (
        numeric_df.corr()[target_col]
        .abs()
        .sort_values(ascending=False)
        .head(12)
        .index
    )
    corr_matrix = numeric_df[top_corr_cols].corr()

    sns.heatmap(
        corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5
    )
    plt.title(
        'Top Features Correlation Heatmap', fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(f'{output_dir}/4_correlation_heatmap.png', dpi=300)
    plt.close()
    print('Saved: 4_correlation_heatmap.png')

    print(
        f"\nAll visualizations generated successfully in the '{output_dir}/' folder!"
    )


if __name__ == '__main__':
    create_visualizations()
