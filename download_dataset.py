"""
Download Telecom Customer Churn Dataset
This script downloads the dataset from Kaggle or creates sample data
"""

import os
import pandas as pd
import numpy as np

def create_sample_dataset():
    """Create a sample dataset if Kaggle download fails"""
    print("Creating sample telecom churn dataset...")
    
    np.random.seed(42)
    n_samples = 7043  # Same as original Kaggle dataset
    
    # Generate sample data
    data = {
        'customerID': [f'CUST{i:04d}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.84, 0.16]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples),
        'tenure': np.random.randint(0, 73, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
        'PaymentMethod': np.random.choice([
            'Electronic check', 'Mailed check', 
            'Bank transfer (automatic)', 'Credit card (automatic)'
        ], n_samples),
        'MonthlyCharges': np.random.uniform(18.0, 119.0, n_samples),
        'TotalCharges': np.random.uniform(18.0, 8684.0, n_samples),
        'Churn': np.random.choice(['Yes', 'No'], n_samples, p=[0.27, 0.73])
    }
    
    df = pd.DataFrame(data)
    
    # Make some correlations more realistic
    # Customers with longer tenure are less likely to churn
    for idx in range(len(df)):
        if df.loc[idx, 'tenure'] > 50:
            if np.random.random() > 0.7:
                df.loc[idx, 'Churn'] = 'No'
        elif df.loc[idx, 'tenure'] < 10:
            if np.random.random() > 0.6:
                df.loc[idx, 'Churn'] = 'Yes'
    
    return df

def download_from_kaggle():
    """Try to download from Kaggle using kaggle API"""
    try:
        import kaggle
        print("Downloading dataset from Kaggle...")
        print("Note: You need Kaggle API credentials configured")
        print("Visit: https://www.kaggle.com/docs/api")
        
        # Download the dataset
        kaggle.api.dataset_download_files(
            'blastchar/telco-customer-churn',
            path='data',
            unzip=True
        )
        print("✓ Dataset downloaded successfully from Kaggle!")
        return True
    except ImportError:
        print("⚠ Kaggle library not installed")
        print("Install it with: pip install kaggle")
        return False
    except Exception as e:
        print(f"⚠ Could not download from Kaggle: {e}")
        return False

def main():
    print("=" * 60)
    print("TELECOM CHURN DATASET SETUP")
    print("=" * 60)
    print()
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    # Check if dataset already exists
    if os.path.exists('data/telecom_churn.csv'):
        print("✓ Dataset already exists!")
        df = pd.read_csv('data/telecom_churn.csv')
        print(f"  Rows: {len(df)}")
        print(f"  Columns: {len(df.columns)}")
        return
    
    # Try Kaggle first
    print("Option 1: Downloading from Kaggle...")
    if download_from_kaggle():
        # Rename file if needed
        if os.path.exists('data/WA_Fn-UseC_-Telco-Customer-Churn.csv'):
            os.rename(
                'data/WA_Fn-UseC_-Telco-Customer-Churn.csv',
                'data/telecom_churn.csv'
            )
            print("✓ Dataset renamed to telecom_churn.csv")
        return
    
    # Fallback to sample data
    print()
    print("Option 2: Creating sample dataset...")
    df = create_sample_dataset()
    df.to_csv('data/telecom_churn.csv', index=False)
    print(f"✓ Sample dataset created!")
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {len(df.columns)}")
    print(f"  Location: data/telecom_churn.csv")
    print()
    print("Note: This is synthetic data for learning purposes.")
    print("For real Kaggle dataset:")
    print("  1. Install: pip install kaggle")
    print("  2. Setup API key: https://www.kaggle.com/docs/api")
    print("  3. Run this script again")
    print()

if __name__ == "__main__":
    main()