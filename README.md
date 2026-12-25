# E-commerce-Customer-Segmentation
# E-commerce Customer Segmentation Using Machine Learning

## 1. Project Overview

This project focuses on predicting customer segments in an e-commerce business using Machine Learning techniques.

The objective is to classify customers into four categories based on their demographic information, purchasing behaviour, shopping preferences, and other customer-related features.

The project is developed as an AI & ML Capstone Project.

## 2. Project Objectives

- Understand and analyze e-commerce customer data.
- Perform Exploratory Data Analysis (EDA).
- Handle missing values and preprocess data.
- Train and evaluate multiple Machine Learning models.
- Compare model performance using evaluation metrics.
- Select and save the final trained model.

## 3. Customer Segments

The project considers four customer categories:

- Consumer
- Premium
- Small Business
- Enterprise

## 4. Dataset Information

- Dataset: E-commerce Customer Segmentation 2026
- Total Records: 50,000
- Original Features: 52 input columns and 1 target column
- Target Variable: `customer_segment`
- Training Data: 40,000 records
- Testing Data: 10,000 records

The dataset contains customer demographics, purchasing behaviour, shopping preferences, and other relevant information.

## 5. Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## 6. Data Preprocessing

The following preprocessing techniques were applied:

- Duplicate checking and removal.
- Removal of unnecessary and leakage-related columns.
- Handling missing numerical values using Median Imputation.
- Handling missing categorical values using Constant Imputation.
- Feature scaling using StandardScaler.
- Categorical encoding using OneHotEncoder.
- Train-test split using an 80:20 ratio with stratification.

## 7. Machine Learning Algorithms

Four Machine Learning algorithms were initially trained and evaluated:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)

An additional Improved Random Forest model was also evaluated.

## 8. Model Evaluation Results

| Model | Testing Accuracy | Weighted F1-Score |
|---|---:|---:|
| Logistic Regression | 44.67% | 28.39% |
| Decision Tree | 31.60% | 31.51% |
| Random Forest | 44.86% | 28.43% |
| KNN | 37.56% | 32.40% |
| Improved Random Forest | 31.08% | 31.33% |

## 9. Final Model Selection

K-Nearest Neighbors (KNN) was selected as the final model because it achieved the highest weighted F1-score among the evaluated models (32.40%).

The trained KNN pipeline was saved using Joblib.

Model File: `customer_segmentation_model.pkl`

**Note:** The evaluation results indicate that the models have limited predictive performance on this dataset. Further feature engineering and model optimization may improve the results.

## 10. Project Files

- `AI-ML-Capstone.ipynb` – Complete Jupyter Notebook containing data analysis, preprocessing, model training, and evaluation.
- `customer_segmentation_model.pkl` – Saved trained Machine Learning pipeline.
- `README.md` – Project documentation.

## 11. How to Run the Project

**Step 1:** Install the required libraries.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

**Step 2:** Open the Jupyter Notebook.

```bash
jupyter notebook
```

**Step 3:** Open `AI-ML-Capstone.ipynb`.

**Step 4:** Keep the required dataset CSV file in the location expected by the notebook.

**Step 5:** Run the notebook cells sequentially.

## 12. Loading the Saved Model

```python
import joblib

model = joblib.load("customer_segmentation_model.pkl")

# Predict customer segments
predictions = model.predict(X_test.head(10))

print(predictions)
```

## 13. Future Improvements

- Improve model accuracy and generalization.
- Perform advanced feature engineering.
- Explore additional classification algorithms.
- Apply hyperparameter tuning.
- Improve prediction performance across all customer segments.

## 14. Author

**Shivendra Rajak**

Domain: AI & Machine Learning

Project: E-commerce Customer Segmentation Using Machine Learning

GitHub: https://github.com/shivendrarajak/E-commerce-Customer-Segmentation

---

*Developed as an AI & ML Capstone Project.*
