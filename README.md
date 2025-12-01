# Credit Card Behaviour Score Prediction Using Classification and Risk-Based Techniques

## 📋 Project Overview

This project develops a **machine learning classification model** to predict whether credit card customers will default on their payment in the next billing cycle. Bank A uses this predictive "Behaviour Score" to proactively manage credit risk, trigger early warning systems, and optimize credit exposure.

**Key Objective**: Build a financially interpretable model that identifies high-risk customers in advance, enabling the bank to take preventive action before defaults occur.

---

## 📊 Dataset

- **Size**: 30,000+ anonymized credit card customer records
- **Format**: CSV files
  - `train_dataset_final1.csv` - Training dataset
  - `validate_dataset_final.csv` - Validation dataset
- **Target Variable**: `DEFAULT` (Binary: 0 = Non-defaulter, 1 = Defaulter)
- **Class Distribution**: ~79% Non-defaulters, ~21% Defaulters (Imbalanced dataset)

### Data Dictionary

| Category | Variables | Description |
|----------|-----------|-------------|
| **Demographics** | `age`, `sex`, `education`, `marriage` | Customer personal information |
| **Credit Info** | `LIMIT_BAL` | Customer credit limit |
| **Payment History** (6 months) | `PAY_JAN` to `PAY_JUNE` | Payment status: -1 (on-time), 0 (partial payment), >0 (months overdue) |
| **Bill Amounts** (6 months) | `BILL_AMT_JAN` to `BILL_AMT_JUNE` | Monthly bill statement amounts |
| **Payment Amounts** (6 months) | `PAY_AMT_JAN` to `PAY_AMT_JUNE` | Actual payments made by customers |

---

## 🔧 Technologies & Libraries

```python
# Data Processing
pandas, numpy

# Visualization
matplotlib, seaborn

# Machine Learning
scikit-learn, xgboost, lightgbm

# Class Imbalance Handling
imbalanced-learn (SMOTE, SMOTETomek)

# Model Evaluation
sklearn.metrics (confusion matrix, ROC-AUC, classification report, etc.)
```

---

## 🚀 Project Workflow

### 1. **Data Loading & Exploration**
   - Load training dataset
   - Examine shape, data types, and basic statistics
   - Identify missing values (126 nulls in age column)

### 2. **Data Cleaning & Preprocessing**
   - Fill missing age values with median
   - Standardize categorical variables:
     - Education: Consolidate unknown levels (0, 5, 6) → "Others" (4)
     - Marriage: Group unmapped values (0) → "Others" (3)
   - Rename columns for clarity (e.g., `pay_0` → `PAY_JUNE`)

### 3. **Exploratory Data Analysis (EDA)**
   - **Target Distribution**: Visualize class imbalance
   - **Demographics**: Analyze age, education, marriage, sex impact on default
   - **Financial Behavior**: 
     - Credit limit distribution
     - Bill amounts vs. default rate
     - Payment status trends
   - **Feature Correlation**: Identify strongest predictors of default
   - **Key Finding**: Payment history is the strongest predictor; demographic factors are weaker

### 4. **Feature Engineering**
   - One-hot encode categorical variables (education, marriage, payment status)
   - Remove non-predictive features (Customer_ID)
   - Standardize numeric features using StandardScaler
   - Train-Test Split: 70-30 with stratification

### 5. **Handling Class Imbalance**
   
   **Strategy 1: Weighted Approach**
   - Use `XGBClassifier` with `scale_pos_weight=3.521` (ratio of majority to minority class)
   - Penalizes minority class errors during training
   
   **Strategy 2: Resampling**
   - Apply **SMOTETomek**: Combines SMOTE (oversampling) + Tomek Links (undersampling)
   - Creates synthetic defaulter samples while removing borderline non-defaulters
   - Produces balanced training data for models

### 6. **Model Building & Hyperparameter Tuning**

   **Models Trained:**
   - Logistic Regression
   - XGBoost (standard & imbalanced variants)
   - Random Forest
   - LightGBM
   - KNeighborsClassifier

   **Tuning Methods:**
   - GridSearchCV (exhaustive search)
   - RandomizedSearchCV (random sampling)
   - StratifiedKFold (3-fold cross-validation)
   - Scoring Metric: F1-score (balances precision & recall)

   **Best Hyperparameters (Examples):**
   - **Logistic Regression**: penalty='l2', C=0.1, solver='saga'
   - **XGBoost**: max_depth=5, learning_rate=0.4, n_estimators=400

### 7. **Model Evaluation**

   **Metrics Used:**
   - **Accuracy**: Overall correctness (⚠️ misleading for imbalanced data)
   - **Precision**: Of predicted defaulters, how many actually default?
   - **Recall**: Of actual defaulters, how many were caught? (High recall = fewer missed defaults)
   - **F1-Score**: Harmonic mean of precision & recall
   - **ROC-AUC**: Model's discriminative ability across thresholds
   - **Confusion Matrix**: TP, TN, FP, FN breakdown

---

## 📈 Key Findings

### **EDA Insights**

1. **Class Imbalance**: 
   - Non-defaulters: 23,364 (78.8%)
   - Defaulters: 6,636 (21.2%)
   - Imbalance ratio: 3.52:1

2. **Age Impact**:
   - Default rate increases with age
   - 21-30 years: ~15% default rate
   - 71-80 years: ~35% default rate

3. **Education & Marriage**:
   - Minimal correlation with default
   - University/Graduate educated: Majority of customer base
   - Singles & married nearly equally distributed

4. **Sex**:
   - More female customers (55%)
   - Males have slightly higher default rate

5. **Payment History** (Strongest Predictor):
   - Customers with delayed payments (>0 months overdue) → High default risk
   - On-time payment history (-1) → Low default risk
   - Clear pattern: Payment behavior predicts future default

6. **Bill Amounts**:
   - Most defaults occur in 0-100,000 bill range
   - Higher bills show proportionally lower default rates

7. **Feature Correlations**:
   - Strong: Payment status variables (PAY_*)
   - Moderate: Bill amounts (BILL_AMT_*)
   - Weak: Demographics (age, education)
   - Multicollinearity detected among related variables

### **Model Performance**

**Imbalanced Data Approach:**
- High accuracy but misses defaulters
- XGBoost with class weight: Best performance
- Lower recall (misses some actual defaults)

**SMOTETomek Balanced Data Approach:**
- Better recall (catches more defaulters)
- Slight precision decrease (more false alarms)
- **Recommended for risk management** (false alarms better than missed defaults)

---

## 💡 Business Insights & Applications

### **Risk Identification**
- 🚨 Flag customers with 2+ months payment delay for immediate review
- 📊 Create risk segments based on model probability scores
- 💰 Adjust credit limits for high-risk customers proactively

### **Early Warning System**
- Monitor payment status trends monthly
- Trigger alerts before customer reaches critical default probability
- Enable proactive customer outreach and support

### **Credit Management**
- Prioritize collection efforts on high-probability defaulters
- Reduce credit exposure for repeat offenders
- Implement dynamic pricing based on default risk

### **Decision Making**
- Use model predictions to inform credit decisions
- Balance approvals vs. risk (higher threshold for risky profiles)
- Measure model performance in production and retrain quarterly

---

## 📁 Project Structure

```
.
├── Credit Card Behaviour Score Prediction...ipynb    # Main Jupyter notebook
├── train_dataset_final1.csv                          # Training data (30,000+ records)
├── validate_dataset_final.csv                        # Validation data
├── README.md                                         # This file
└── requirements.txt                                  # Python dependencies (optional)
```

---

## 🔧 Installation & Setup

### **Prerequisites**
- Python 3.7+
- Jupyter Notebook

### **Step 1: Clone or Download Repository**
```bash
git clone https://github.com/gautamraj5488/Credit-Card-Behaviour-Score-Prediction-Using-Classification-and-Risk-Based-Techniques.git
cd "Credit Card Behaviour Score Prediction Using Classification and Risk-Based Techniques"
```

### **Step 2: Install Dependencies**
```bash
pip install numpy pandas seaborn matplotlib scikit-learn imbalanced-learn xgboost lightgbm scipy
```

Or upgrade existing packages:
```bash
pip install --upgrade scikit-learn imbalanced-learn xgboost lightgbm
```

### **Step 3: Run Jupyter Notebook**
```bash
jupyter notebook "Credit Card Behaviour Score Prediction Using Classification and Risk-Based Techniques.ipynb"
```

### **Step 4: Execute All Cells**
- Click "Run All" or press `Ctrl+A` then `Shift+Enter`
- Ensure datasets are in the same directory as the notebook

---

## 📊 Notebook Structure

| Section | Purpose | Cells |
|---------|---------|-------|
| **1. Introduction** | Project overview & objectives | 1-7 |
| **2. Data Loading** | Import datasets and libraries | 8-13 |
| **3. Data Cleaning** | Handle missing values, standardize categories | 14-24 |
| **4. EDA** | Explore distributions, relationships, correlations | 25-70 |
| **5. Feature Engineering** | One-hot encoding, scaling, train-test split | 71-90 |
| **6. Model Building** | Define & train models without resampling | 91-110 |
| **7. Class Imbalance** | Apply SMOTETomek and retrain | 111-120 |
| **8. Hyperparameter Tuning** | Grid/Random search for optimal parameters | 121-130 |
| **9. Evaluation** | Compare models and select best performer | 131-140+ |

---

## 🎯 Model Selection Criteria

**For Production Deployment:**
1. **High Recall** (catch 95%+ of actual defaulters)
2. **Reasonable Precision** (avoid excessive false alarms >10%)
3. **ROC-AUC > 0.75** (good discriminative ability)
4. **Interpretability** (understand why predictions are made)

**Recommended**: XGBoost with SMOTETomek (balanced data) due to:
- Best recall performance
- Fast inference
- Feature importance visualization
- Handles nonlinear patterns

---

## ⚠️ Important Considerations

### **Class Imbalance Handling**
- ✅ Using balanced data (SMOTETomek) recommended for credit risk
- ❌ Pure accuracy not a good metric due to imbalance
- 📌 F1-score and Recall more important than Accuracy

### **Data Leakage**
- StandardScaler fitted on training data only
- Cross-validation uses stratification
- Test set never seen during hyperparameter tuning

### **Model Interpretability**
- Payment status variables (PAY_*) dominate predictions
- Older age → slightly higher risk
- Use SHAP values or feature importance for business explanation

### **Production Considerations**
- Retrain quarterly with fresh data
- Monitor model drift (changing customer behavior)
- Implement threshold tuning based on business costs
- Consider false negatives (missed defaults) more costly than false positives

---

## 📚 References & Resources

- **Class Imbalance**: [imbalanced-learn Documentation](https://imbalanced-learn.org/)
- **XGBoost**: [XGBoost Documentation](https://xgboost.readthedocs.io/)
- **Evaluation Metrics**: [Scikit-learn Metrics Guide](https://scikit-learn.org/stable/modules/model_evaluation.html)
- **Feature Engineering**: [Feature Scaling in ML](https://scikit-learn.org/stable/modules/preprocessing.html)

---

## 🤝 Contributing

This is a credit risk modeling project developed for educational and research purposes. For improvements:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push and create a Pull Request

---

## 📄 License

This project is open-source. Check the repository for specific license details.

---

## 👨‍💼 Author

**Gautam Raj**  
GitHub: [@gautamraj5488](https://github.com/gautamraj5488)  
Project: [Credit-Card-Behaviour-Score-Prediction](https://github.com/gautamraj5488/Credit-Card-Behaviour-Score-Prediction-Using-Classification-and-Risk-Based-Techniques)

---

## 📞 Questions & Support

For questions, issues, or suggestions:
1. Check existing GitHub issues
2. Create a new issue with detailed description
3. Include error messages and environment details

---

## 🎓 Learning Outcomes

By studying this project, you'll understand:
- ✅ End-to-end machine learning workflow
- ✅ Handling imbalanced classification problems
- ✅ Hyperparameter tuning techniques (GridSearch, RandomSearch)
- ✅ Evaluation metrics for imbalanced data
- ✅ Real-world credit risk modeling
- ✅ Feature engineering and selection
- ✅ Ensemble methods (XGBoost, Random Forest, LightGBM)
- ✅ Business applications of ML models

---

**Last Updated**: December 1, 2025  
**Status**: ✅ Complete & Production-Ready
