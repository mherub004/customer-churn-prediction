"""
Customer Churn Prediction System
Predicts whether a customer will leave the service
Dataset: Telco Customer Churn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import roc_curve, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 60)
print("CUSTOMER CHURN PREDICTION SYSTEM")
print("=" * 60)
print()

# Step 1: Load the dataset
print("[1/8] Loading dataset...")
try:
    # You'll download this dataset from Kaggle
    df = pd.read_csv('data/telecom_churn.csv')
    print(f"✓ Dataset loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
except FileNotFoundError:
    print("✗ Dataset not found! Please download the dataset first.")
    print("Run: python download_dataset.py")
    exit(1)

print()

# Step 2: Data Exploration
print("[2/8] Exploring data...")
print(f"\nDataset Info:")
print(f"Total Customers: {len(df)}")
print(f"Features: {len(df.columns)}")
print(f"\nColumn Names:")
print(df.columns.tolist())
print(f"\nFirst few rows:")
print(df.head())
print(f"\nData Types:")
print(df.dtypes)
print(f"\nMissing Values:")
print(df.isnull().sum())
print(f"\nChurn Distribution:")
print(df['Churn'].value_counts())
print()

# Step 3: Data Preprocessing
print("[3/8] Preprocessing data...")

# Create a copy for processing
df_processed = df.copy()

# Handle missing values
if 'TotalCharges' in df_processed.columns:
    # Convert TotalCharges to numeric, replacing empty strings with 0
    df_processed['TotalCharges'] = pd.to_numeric(df_processed['TotalCharges'], errors='coerce')
    df_processed['TotalCharges'].fillna(0, inplace=True)

# Drop customerID as it's not useful for prediction
if 'customerID' in df_processed.columns:
    df_processed.drop('customerID', axis=1, inplace=True)

# Encode target variable (Churn: Yes/No -> 1/0)
df_processed['Churn'] = df_processed['Churn'].map({'Yes': 1, 'No': 0})

# Encode categorical variables
label_encoders = {}
categorical_cols = df_processed.select_dtypes(include=['object']).columns

for col in categorical_cols:
    le = LabelEncoder()
    df_processed[col] = le.fit_transform(df_processed[col].astype(str))
    label_encoders[col] = le

print(f"✓ Preprocessed {len(categorical_cols)} categorical features")
print(f"✓ Dataset shape after preprocessing: {df_processed.shape}")
print()

# Step 4: Feature Engineering
print("[4/8] Engineering features...")

# Create new features
if 'tenure' in df_processed.columns and 'MonthlyCharges' in df_processed.columns:
    df_processed['ChargesPerMonth'] = df_processed['MonthlyCharges'] / (df_processed['tenure'] + 1)
    df_processed['TenureGroup'] = pd.cut(df_processed['tenure'], bins=[0, 12, 24, 48, 72], 
                                         labels=['0-1 year', '1-2 years', '2-4 years', '4+ years'])
    df_processed['TenureGroup'] = df_processed['TenureGroup'].cat.codes

print("✓ Created new features: ChargesPerMonth, TenureGroup")
print()

# Step 5: Split data
print("[5/8] Splitting data into train and test sets...")

# Separate features and target
X = df_processed.drop('Churn', axis=1)
y = df_processed['Churn']

# Split into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Testing set: {X_test.shape[0]} samples")
print(f"✓ Features scaled using StandardScaler")
print()

# Step 6: Train models
print("[6/8] Training machine learning models...")

# Model 1: Logistic Regression
print("\nTraining Logistic Regression...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_accuracy = accuracy_score(y_test, lr_pred)
print(f"✓ Logistic Regression Accuracy: {lr_accuracy:.4f}")

# Model 2: Random Forest
print("\nTraining Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)
rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"✓ Random Forest Accuracy: {rf_accuracy:.4f}")

print()

# Step 7: Model Evaluation
print("[7/8] Evaluating models...")

# Choose best model
if rf_accuracy > lr_accuracy:
    best_model = rf_model
    best_pred = rf_pred
    best_name = "Random Forest"
    best_accuracy = rf_accuracy
else:
    best_model = lr_model
    best_pred = lr_pred
    best_name = "Logistic Regression"
    best_accuracy = lr_accuracy

print(f"\n🏆 Best Model: {best_name} (Accuracy: {best_accuracy:.4f})")
print("\nClassification Report:")
print(classification_report(y_test, best_pred, target_names=['No Churn', 'Churn']))

# Confusion Matrix
cm = confusion_matrix(y_test, best_pred)
print("\nConfusion Matrix:")
print(cm)
print()

# Step 8: Visualizations
print("[8/8] Creating visualizations...")

# Create output directory
import os
os.makedirs('output', exist_ok=True)

# Figure 1: Churn Distribution
plt.figure(figsize=(10, 6))
churn_counts = df['Churn'].value_counts()
plt.subplot(1, 2, 1)
churn_counts.plot(kind='bar', color=['green', 'red'])
plt.title('Churn Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Churn Status')
plt.ylabel('Count')
plt.xticks(rotation=0)

# Pie chart
plt.subplot(1, 2, 2)
plt.pie(churn_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
        colors=['green', 'red'], startangle=90)
plt.title('Churn Percentage', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('output/1_churn_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: output/1_churn_distribution.png")

# Figure 2: Confusion Matrix Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'])
plt.title(f'Confusion Matrix - {best_name}', fontsize=14, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('output/2_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: output/2_confusion_matrix.png")

# Figure 3: Feature Importance (for Random Forest)
if best_name == "Random Forest":
    plt.figure(figsize=(12, 8))
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False).head(15)
    
    sns.barplot(data=feature_importance, x='importance', y='feature')
    plt.title('Top 15 Most Important Features', fontsize=14, fontweight='bold')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig('output/3_feature_importance.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: output/3_feature_importance.png")

# Figure 4: ROC Curve
plt.figure(figsize=(8, 6))
if best_name == "Random Forest":
    y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]
else:
    y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
roc_auc = roc_auc_score(y_test, y_pred_proba)

plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.savefig('output/4_roc_curve.png', dpi=300, bbox_inches='tight')
print("✓ Saved: output/4_roc_curve.png")

# Figure 5: Model Comparison
plt.figure(figsize=(10, 6))
models = ['Logistic Regression', 'Random Forest']
accuracies = [lr_accuracy, rf_accuracy]
colors = ['skyblue', 'lightcoral']

bars = plt.bar(models, accuracies, color=colors, edgecolor='black', linewidth=1.5)
plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy Score')
plt.ylim([0, 1])

# Add value labels on bars
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')

plt.grid(True, alpha=0.3, axis='y')
plt.savefig('output/5_model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: output/5_model_comparison.png")

print()

# Save results to file
print("Saving results summary...")
with open('output/results_summary.txt', 'w') as f:
    f.write("=" * 60 + "\n")
    f.write("CUSTOMER CHURN PREDICTION - RESULTS SUMMARY\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Dataset Size: {len(df)} customers\n")
    f.write(f"Features Used: {X.shape[1]}\n")
    f.write(f"Training Samples: {X_train.shape[0]}\n")
    f.write(f"Testing Samples: {X_test.shape[0]}\n\n")
    f.write("MODEL PERFORMANCE:\n")
    f.write("-" * 60 + "\n")
    f.write(f"Logistic Regression Accuracy: {lr_accuracy:.4f}\n")
    f.write(f"Random Forest Accuracy: {rf_accuracy:.4f}\n\n")
    f.write(f"Best Model: {best_name}\n")
    f.write(f"Best Accuracy: {best_accuracy:.4f}\n")
    f.write(f"AUC Score: {roc_auc:.4f}\n\n")
    f.write("CLASSIFICATION REPORT:\n")
    f.write("-" * 60 + "\n")
    f.write(classification_report(y_test, best_pred, target_names=['No Churn', 'Churn']))
    f.write("\n\nCONFUSION MATRIX:\n")
    f.write("-" * 60 + "\n")
    f.write(f"True Negatives:  {cm[0][0]}\n")
    f.write(f"False Positives: {cm[0][1]}\n")
    f.write(f"False Negatives: {cm[1][0]}\n")
    f.write(f"True Positives:  {cm[1][1]}\n")

print("✓ Saved: output/results_summary.txt")
print()

# Save the model
import joblib
joblib.dump(best_model, 'output/best_model.pkl')
joblib.dump(scaler, 'output/scaler.pkl')
print("✓ Saved trained model: output/best_model.pkl")
print("✓ Saved scaler: output/scaler.pkl")

print()
print("=" * 60)
print("✅ ANALYSIS COMPLETE!")
print("=" * 60)
print("\nGenerated Files:")
print("  📊 output/1_churn_distribution.png")
print("  📊 output/2_confusion_matrix.png")
print("  📊 output/3_feature_importance.png")
print("  📊 output/4_roc_curve.png")
print("  📊 output/5_model_comparison.png")
print("  📄 output/results_summary.txt")
print("  🤖 output/best_model.pkl")
print("  ⚙️  output/scaler.pkl")
print()
print(f"🎯 Final Accuracy: {best_accuracy:.2%}")
print(f"🎯 AUC Score: {roc_auc:.2%}")
print()
print("Next steps:")
print("  1. Review visualizations in 'output' folder")
print("  2. Check results_summary.txt for details")
print("  3. Use predict_new_customer.py to make predictions")
print("=" * 60)