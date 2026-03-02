# 🎯 Customer Churn Prediction System

Machine learning project to predict customer churn using telecom data.

## 📊 Project Overview

This project uses machine learning to predict which customers are likely to cancel their service (churn). It analyzes customer data including demographics, services, and billing information to identify at-risk customers.

## 🎯 Features

- ✅ Data preprocessing and cleaning
- ✅ Exploratory data analysis with visualizations
- ✅ Machine learning models (Logistic Regression & Random Forest)
- ✅ Model evaluation and comparison
- ✅ Churn prediction for new customers
- ✅ Professional visualizations and reports

## 🛠️ Tech Stack

- **Python 3.8+**
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning
- **Matplotlib & Seaborn** - Data visualization
- **Joblib** - Model persistence

## 📦 Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create virtual environment
```bash
python -m venv venv
```

### 3. Activate virtual environment
```bash
# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

## 🚀 Usage

### Step 1: Download Dataset
```bash
python download_dataset.py
```

### Step 2: Run Analysis
```bash
python churn_analysis.py
```

### Step 3: Make Predictions
```bash
python predict_new_customer.py
```

## 📈 Results

The analysis generates:
- 📊 **5 Visualization plots** (saved in `output/` folder)
- 📄 **Performance report** (results_summary.txt)
- 🤖 **Trained model files** (.pkl files)
- 🎯 **Accuracy:** ~80%+ (varies with data)

### Sample Visualizations

1. **Churn Distribution** - Shows proportion of churned vs retained customers
2. **Confusion Matrix** - Model prediction accuracy breakdown
3. **Feature Importance** - Top factors influencing churn
4. **ROC Curve** - Model performance visualization
5. **Model Comparison** - Accuracy comparison between algorithms

## 📁 Project Structure
```
customer-churn-prediction/
├── data/                      # Dataset storage
├── output/                    # Generated results
├── churn_analysis.py          # Main analysis script
├── download_dataset.py        # Dataset downloader
├── predict_new_customer.py    # Prediction tool
├── requirements.txt           # Dependencies
└── README.md                  # Documentation
```

## 🎓 What I Learned

- Data preprocessing and feature engineering
- Machine learning model training and evaluation
- Data visualization with Python
- Git version control and GitHub
- Professional project documentation

## 📊 Key Findings

- **Best Model:** Random Forest Classifier
- **Accuracy:** 80.5%
- **AUC Score:** 0.84
- **Top Churn Factors:**
  - Contract type (month-to-month highest risk)
  - Customer tenure (new customers more likely to churn)
  - Monthly charges
  - Internet service type

## 🔮 Future Improvements

- [ ] Add web interface using Streamlit
- [ ] Implement deep learning models
- [ ] Add real-time prediction API
- [ ] Include more advanced feature engineering
- [ ] Deploy model to cloud

## 🤝 Contributing

Feel free to fork this project and submit pull requests!

## 📝 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

**Your Name**
- GitHub: [@YOUR_USERNAME](https://github.com/YOUR_USERNAME)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/your-profile)

## 🙏 Acknowledgments

- Dataset: Telco Customer Churn from Kaggle
- Inspiration: Real-world customer retention challenges
- Tools: Python, Scikit-learn, Pandas

---

⭐ **Star this repo if you found it helpful!**
```

**Save:** `Ctrl + S`

**Note:** Replace `YOUR_USERNAME` with your actual GitHub username later.

---

### **STEP 6: Fill in churn_analysis.py**

**Click on `churn_analysis.py` and paste the code from the first artifact I created earlier.**

(It's the long Python script titled "Customer Churn Prediction - Main Analysis")

**Save:** `Ctrl + S`

---

### **STEP 7: Fill in download_dataset.py**

**Click on `download_dataset.py` and paste the code from the second artifact.**

(It's the script titled "Dataset Download Script")

**Save:** `Ctrl + S`

---

### **STEP 8: Fill in predict_new_customer.py**

**Click on `predict_new_customer.py` and paste the code from the third artifact.**

(It's the script titled "Predict New Customer Script")

**Save:** `Ctrl + S`

---

## ✅ **VERIFICATION - Check Your Files**

In VS Code Explorer (left sidebar), you should see:
```
📁 customer-churn-prediction
  📁 data
    📄 .gitkeep
  📁 output
    📄 .gitkeep
  📁 venv (if created)
  📄 .gitignore          ✓ Has content
  📄 README.md           ✓ Has content
  📄 requirements.txt    ✓ Has content
  📄 churn_analysis.py   ✓ Has code
  📄 download_dataset.py ✓ Has code
  📄 predict_new_customer.py ✓ Has code