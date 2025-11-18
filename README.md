# 🚀 Machine Learning Workflow Case Study: Spaceship Titanic

## Overview
The **Spaceship Titanic dataset**, created for a Kaggle competition, is a fictional sci‑fi scenario inspired by the classic Titanic challenge. It contains passenger records from a luxury interstellar cruise ship that collides with a spacetime anomaly. The task is a **binary classification problem**: predicting whether passengers were *transported to another dimension* (`True`) or not (`False`).

---

# Part I: Data Preparation – Inspection and Cleaning

1. **Import Important Libraries**  
   Import all necessary libraries (`pandas`, `scikit-learn`, `joblib`) for preprocessing, analysis, and model training.

2. **Data Inspection**  
   Load and explore the dataset (`train.csv`) to understand its structure.  
   - Check duplicates and missing values.  
   - Inspect column types and distributions.

3. **Feature Engineering**  
   Drop irrelevant features (`PassengerId`, `Name`, `Cabin`) that do not contribute meaningfully to the classification task.  
   Retain relevant features such as `HomePlanet`, `Destination`, `CryoSleep`, `VIP`, `Age`, and expenditure columns.

4. **Separate Explanatory and Target Variables**  
   - Features: explanatory variables.  
   - Target: `Transported` (binary classification: `True`/`False`).

5. **Handling Missing Values**  
   - Numerical → median imputation.  
   - Categorical → most frequent imputation.

6. **Preprocessing Pipeline**  
   Build a pipeline to ensure consistency:  
   - Scale numerical data with `StandardScaler`.  
   - Encode categorical data with `OneHotEncoder` (handling unseen categories).  

---

# Part II: Model Training and Evaluation

Six models were implemented and evaluated:

1. **Linear Regression**  
   Evaluated with regression metrics (MSE, R²).  

2. **Logistic Regression**  
   Trained and evaluated with accuracy, precision, recall, and F1-score.  
   → Identified as the best-performing model.  

3. **Decision Tree Regressor**  
   Assessed with regression metrics.  

4. **Decision Tree Classifier**  
   Evaluated with accuracy, confusion matrix, and classification report.  

5. **Random Forest Regressor**  
   Compared using regression metrics.  

6. **Random Forest Classifier**  
   Evaluated with classification metrics, showing strong performance on complex patterns.  

---

# Part III: Evaluation and Selection of the Best Model

- **Logistic Regression Selected**  
  - High accuracy (~77–78%) on both training and testing sets.  
  - Balanced precision, recall, and F1-score.  

- **Confusion Matrix & Classification Report**  
  Generated to provide detailed insights into model strengths and weaknesses.  

- **Reusable Model Pipeline**  
  Combined preprocessing + Logistic Regression into a single pipeline.  
  Saved with `joblib` (`best_pipeline.pkl`) for seamless reuse.  

---

# Part IV: Prediction on Unseen Data

1. **Handle Unseen Data**  
   Load `test.csv` (4,277 rows, no `Transported` column).  
   Apply the saved preprocessing pipeline to ensure consistent handling of missing values, scaling, and encoding.  

2. **Predictions**  
   Use the Logistic Regression pipeline to predict `Transported` for unseen passengers.  

3. **Results Output**  
   Save predictions into `predictions.csv` alongside the original test dataset for downstream tasks.  

---

## Dataset Summary
- **Train set (`train.csv`)**: 8,693 rows, 14 columns, includes the target `Transported`.  
- **Test set (`test.csv`)**: 4,277 rows, same features but without the target column.  
- **Features**:  
  - Categorical: `HomePlanet`, `Destination`  
  - Boolean: `CryoSleep`, `VIP`  
  - Numerical: `Age`, `RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`  
  - Structured: `Cabin`, `PassengerId` (often dropped as non‑predictive)  

---

## 📌 Why It’s a Good Example
- **Feature diversity**: mix of categorical, numerical, and boolean data.  
- **Preprocessing challenges**: missing values, scaling, one‑hot encoding.  
- **Model variety**: Logistic Regression, Decision Trees, Random Forests.  
- **Pipeline design**: reproducible preprocessing + modeling workflow.  
- **Evaluation**: accuracy, confusion matrix, classification report.  
- **Deployment**: saving and reusing trained pipelines (`best_pipeline.pkl`).  

---

## 🎯 Use Case
This dataset serves as a **complete ML workflow case study**. It demonstrates how to go from raw data → preprocessing → modeling → evaluation → deployment. It’s widely used as a teaching example in machine learning, data science, and data engineering.
