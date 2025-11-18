# test_dataset.py
# Evaluate predictions of the best model on test.csv

import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Part I: Inspect Test Data

df_test = pd.read_csv('test.csv')
print("Test Dataset Preview:\n", df_test.head())
print(df_test.info())
print("Columns:", df_test.columns)

# Check duplicates and missing values
print("Duplicate rows:", df_test.duplicated().sum())
print("Missing values per column:\n", df_test.isna().sum())
print("Total missing values:", df_test.isna().sum().sum())

# Drop irrelevant columns (same as training preprocessing)
df_test = df_test.drop(['PassengerId', 'Name', 'Cabin'], axis=1)

# Part II: Load Best Pipeline

# Load the pipeline trained on train.csv (from train_dataset.py)
best_pipeline = joblib.load('best_pipeline.pkl')

# Part III: Make Predictions

# Apply preprocessing + model to test.csv
predictions = best_pipeline.predict(df_test)

# Add predictions to the dataframe
df_test['Transported'] = predictions

# Save predictions
df_test.to_csv('predictions.csv', index=False)
print("Predictions saved to 'predictions.csv'")

# Show preview of results
print(df_test.head())
