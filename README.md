# 🚢 Titanic Survival Prediction

## 📌 Description  
This project predicts passenger survival on the Titanic using machine learning. It includes data preprocessing, feature engineering, model training with Logistic Regression, and evaluation metrics. The solution handles class imbalance and provides a structured pipeline for reproducibility.

---

## 🧰 Installation  
Install the required dependencies using pip:  
```bash
pip install pandas numpy scikit-learn joblib imbalanced-learn
```

---

## 🚀 Usage  
1. Place the `Titanic.csv` file in the root directory.  
2. Run the script:  
   ```bash
   python main.py
   ```  
3. Output will include:  
   - Model accuracy and classification report  
   - Saved artifacts: `artifacts/preprocessor.joblib` and `artifacts/model.joblib`  

---

## 🌟 Features  
- **Data Loading**: Loads and cleans the Titanic dataset.  
- **Preprocessing**:  
  - Numerical columns (e.g., Age, Fare) are standardized.  
  - Categorical columns (e.g., Embarked) are one-hot encoded.  
- **Data Balancing**: Uses `RandomOverSampler` to address class imbalance.  
- **Model Training**: Trains a Logistic Regression classifier.  
- **Evaluation**: Computes accuracy and classification metrics.  

---

## 📋 Example Workflow  
```python
# Load data  
df = load_data()  

# Preprocess and split  
X, y = preprocess(df, num_col, obj_col)  
X_train, X_test, y_train, y_test = split(X, y)  

# Balance data  
X_train, y_train = balance_data(X_train, y_train)  

# Train model  
model = train_model(Model, X_train, y_train)  

# Evaluate  
evaluate_model(model, X_test, y_test)  
```  
**Output**:  
```
Accuracy: 0.85  
Classification Report:  
              precision    recall  f1-score   support  
         0       0.87      0.89      0.88       178  
         1       0.83      0.77      0.80       122  
```  

---

## 📁 File Structure  
```
├── data_load.py          # Data loading and cleaning  
├── preprocessing.py      # Data preprocessing pipeline  
├── model.py              # Logistic Regression model definition  
├── trainer.py            # Model training and artifact saving  
├── evaluation.py         # Model evaluation metrics  
├── main.py               # Entry point for the pipeline  
├── artifacts/            # Saved models and preprocessors  
│   ├── preprocessor.joblib  
│   └── model.joblib  
└── Titanic.csv           # Input dataset  
```  

---

## 📝 Notes  
- The script assumes the `Titanic.csv` file is in the root directory.  
- Artifacts are saved in the `artifacts/` folder for reuse.  
- Adjust hyperparameters or models as needed for customization.  

---  
Ready to predict survival on the Titanic? 🚀