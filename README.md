# Machine Learning Workflow case study: Spaceship Titanic

## Overview
The **Spaceship Titanic dataset**, created for a Kaggle competition, is a fictional sci‑fi scenario inspired by the classic Titanic challenge. It contains passenger records from a luxury interstellar cruise ship that collides with a spacetime anomaly. The task is a **binary classification problem**: predicting whether passengers were *transported to another dimension* (`True`) or not (`False`).

---

# Part I: Data preparation, inspection and cleaning

1. **Import important libraries**  
   Import all necessary libraries (`pandas`, `scikit-learn`, `joblib`) for preprocessing, analysis, and model training.

2. **Data inspection**  
   Load and explore the dataset (`train.csv`) to understand its structure.  
   - Check duplicates and missing values.  
   - Inspect column types and distributions.

3. **Feature engineering**  
   Drop irrelevant features (`PassengerId`, `Name`, `Cabin`) that do not contribute meaningfully to the classification task.  
   Retain relevant features such as `HomePlanet`, `Destination`, `CryoSleep`, `VIP`, `Age`, and expenditure columns.

4. **Separate explanatory and target variables**  
   - Features: explanatory variables.  
   - Target: `Transported` (binary classification: `True`/`False`).

5. **Handling missing values**  
   - Numerical → median imputation.  
   - Categorical → most frequent imputation.

6. **Preprocessing pipeline**  
   Build a pipeline to ensure consistency:  
   - Scale numerical data with `StandardScaler`.  
   - Encode categorical data with `OneHotEncoder` (handling unseen categories).  

---

# Part II: Model training and evaluation

Six models were implemented and evaluated:

1. **Linear regression**  
   Evaluated with regression metrics (MSE, R²).  

2. **Logistic regression**  
   Trained and evaluated with accuracy, precision, recall, and F1-score.  
   → Identified as the best-performing model.  

3. **Decision tree regressor**  
   Assessed with regression metrics.  

4. **Decision tree classifier**  
   Evaluated with accuracy, confusion matrix, and classification report.  

5. **Random forest regressor**  
   Compared using regression metrics.  

6. **Random forest classifier**  
   Evaluated with classification metrics, showing strong performance on complex patterns.  

---

# Part III: Evaluation and selection of the best model

- **Logistic regression selected**  
  - High accuracy (~77–78%) on both training and testing sets.  
  - Balanced precision, recall, and F1-score.  

- **Confusion matrix & classification report**  
  Generated to provide detailed insights into model strengths and weaknesses.  

- **Reusable model pipeline**  
  Combined preprocessing + Logistic Regression into a single pipeline.  
  Saved with `joblib` (`best_pipeline.pkl`) for seamless reuse.  

---

# Part IV: Prediction on unseen data

1. **Handle unseen data**  
   Load `test.csv` (4,277 rows, no `Transported` column).  
   Apply the saved preprocessing pipeline to ensure consistent handling of missing values, scaling, and encoding.  

2. **Predictions**  
   Use the Logistic Regression pipeline to predict `Transported` for unseen passengers.  

3. **Results output**  
   Save predictions into `predictions.csv` alongside the original test dataset for downstream tasks.  

---

## Dataset summary
- **Train set (`train.csv`)**: 8,693 rows, 14 columns, includes the target `Transported`.  
- **Test set (`test.csv`)**: 4,277 rows, same features but without the target column.  
- **Features**:  
  - Categorical: `HomePlanet`, `Destination`  
  - Boolean: `CryoSleep`, `VIP`  
  - Numerical: `Age`, `RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`  
  - Structured: `Cabin`, `PassengerId` (often dropped as non‑predictive)  

---

## Why it’s a good example
- **Feature diversity**: mix of categorical, numerical, and boolean data.  
- **Preprocessing challenges**: missing values, scaling, one‑hot encoding.  
- **Model variety**: Logistic Regression, Decision Trees, Random Forests.  
- **Pipeline design**: reproducible preprocessing + modeling workflow.  
- **Evaluation**: accuracy, confusion matrix, classification report.  
- **Deployment**: saving and reusing trained pipelines (`best_pipeline.pkl`).  

---

## Use case
This dataset serves as a **complete ML workflow case study**. It demonstrates how to go from raw data → preprocessing → modeling → evaluation → deployment. It’s widely used as a teaching example in machine learning, data science, and data engineering.
