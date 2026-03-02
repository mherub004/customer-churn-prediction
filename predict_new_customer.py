"""
Predict Customer Churn for New Customers
Uses the trained model to make predictions
"""

import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_model():
    """Load the trained model and scaler"""
    try:
        model = joblib.load('output/best_model.pkl')
        scaler = joblib.load('output/scaler.pkl')
        return model, scaler
    except FileNotFoundError:
        print("❌ Model files not found!")
        print("Please run 'python churn_analysis.py' first to train the model.")
        exit(1)

def predict_churn(customer_data, model, scaler):
    """Predict churn probability for a customer"""
    
    # Preprocess the data (same as training)
    df = pd.DataFrame([customer_data])
    
    # Encode categorical variables
    categorical_cols = df.select_dtypes(include=['object']).columns
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # Create engineered features
    if 'tenure' in df.columns and 'MonthlyCharges' in df.columns:
        df['ChargesPerMonth'] = df['MonthlyCharges'] / (df['tenure'] + 1)
        df['TenureGroup'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72], 
                                   labels=[0, 1, 2, 3])
        df['TenureGroup'] = df['TenureGroup'].cat.codes
    
    # Scale features
    df_scaled = scaler.transform(df)
    
    # Make prediction
    prediction = model.predict(df_scaled)[0]
    probability = model.predict_proba(df_scaled)[0]
    
    return prediction, probability

def main():
    print("=" * 60)
    print("CUSTOMER CHURN PREDICTION")
    print("=" * 60)
    print()
    
    # Load model
    print("Loading trained model...")
    model, scaler = load_model()
    print("✓ Model loaded successfully!")
    print()
    
    # Example customer 1: High risk
    print("EXAMPLE 1: High-Risk Customer")
    print("-" * 60)
    customer1 = {
        'gender': 'Female',
        'SeniorCitizen': 0,
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': 2,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'Yes',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 85.0,
        'TotalCharges': 170.0
    }
    
    prediction, probability = predict_churn(customer1, model, scaler)
    
    print("\nCustomer Profile:")
    for key, value in customer1.items():
        print(f"  {key:20s}: {value}")
    
    print(f"\n📊 Prediction Results:")
    print(f"  Churn Risk: {'HIGH ⚠️' if prediction == 1 else 'LOW ✓'}")
    print(f"  Probability of Churn: {probability[1]:.2%}")
    print(f"  Probability of Stay: {probability[0]:.2%}")
    
    if prediction == 1:
        print("\n💡 Recommendations:")
        print("  • Offer contract upgrade with discount")
        print("  • Provide free security/backup services")
        print("  • Contact customer for retention offer")
    
    print()
    print()
    
    # Example customer 2: Low risk
    print("EXAMPLE 2: Low-Risk Customer")
    print("-" * 60)
    customer2 = {
        'gender': 'Male',
        'SeniorCitizen': 0,
        'Partner': 'Yes',
        'Dependents': 'Yes',
        'tenure': 48,
        'PhoneService': 'Yes',
        'MultipleLines': 'Yes',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'Yes',
        'OnlineBackup': 'Yes',
        'DeviceProtection': 'Yes',
        'TechSupport': 'Yes',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'Yes',
        'Contract': 'Two year',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Bank transfer (automatic)',
        'MonthlyCharges': 105.0,
        'TotalCharges': 5040.0
    }
    
    prediction, probability = predict_churn(customer2, model, scaler)
    
    print("\nCustomer Profile:")
    for key, value in customer2.items():
        print(f"  {key:20s}: {value}")
    
    print(f"\n📊 Prediction Results:")
    print(f"  Churn Risk: {'HIGH ⚠️' if prediction == 1 else 'LOW ✓'}")
    print(f"  Probability of Churn: {probability[1]:.2%}")
    print(f"  Probability of Stay: {probability[0]:.2%}")
    
    if prediction == 0:
        print("\n💡 Recommendations:")
        print("  • Customer is satisfied - maintain service quality")
        print("  • Offer loyalty rewards")
        print("  • Consider upselling premium services")
    
    print()
    print("=" * 60)
    print("\nTo predict your own customer:")
    print("  1. Modify the customer dictionary in this script")
    print("  2. Run: python predict_new_customer.py")
    print("=" * 60)

if __name__ == "__main__":
    main()