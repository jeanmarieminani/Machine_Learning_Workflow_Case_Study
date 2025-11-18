# train_dataset.py
# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, mean_squared_error, r2_score
import joblib


# Part I: Data Preparation

# Step 1: Load the dataset
df = pd.read_csv('train.csv')
print("Dataset Preview:\n", df.head())

# Inspect dataset
print(df.info())
print("Columns:", df.columns)

# Check duplicates and missing values
print("Duplicate rows:", df.duplicated().sum())
print("Missing values per column:\n", df.isna().sum())
print("Total missing values:", df.isna().sum().sum())

# Step 2: Drop irrelevant columns
df = df.drop(['PassengerId', 'Name', 'Cabin'], axis=1)

# Step 3: Separate features and target variable
X = df.drop('Transported', axis=1)
y = df['Transported']

# Step 4: Identify numerical and categorical columns
num_columns = X.select_dtypes(include=['int64', 'float64']).columns
cat_columns = X.select_dtypes(include=['object', 'bool']).columns

print("Numerical Columns:", num_columns)
print("Categorical Columns:", cat_columns)

# Step 5: Build preprocessing pipelines
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_columns),
    ('cat', cat_pipeline, cat_columns)
])

# Step 6: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 7: Preprocess the data
X_train_prepared = preprocessor.fit_transform(X_train)
X_test_prepared = preprocessor.transform(X_test)

# Save the preprocessor
joblib.dump(preprocessor, 'preprocessor.pkl')


# Part II: Modeling

# Model 1: Linear Regression (not ideal for classification, but included)
linear_regressor = LinearRegression()
linear_regressor.fit(X_train_prepared, y_train)
y_pred_reg = linear_regressor.predict(X_test_prepared)
print("\nLinearRegression Results:")
print("MSE:", mean_squared_error(y_test, y_pred_reg))
print("R^2:", r2_score(y_test, y_pred_reg))

# Model 2: Logistic Regression
logistic_classifier = LogisticRegression(max_iter=5000, random_state=42)
logistic_classifier.fit(X_train_prepared, y_train)
joblib.dump(logistic_classifier, 'logistic_model.pkl')

y_pred_train = logistic_classifier.predict(X_train_prepared)
y_pred_test = logistic_classifier.predict(X_test_prepared)
print("\nLogisticRegression Results:")
print("Training Accuracy:", accuracy_score(y_train, y_pred_train))
print("Testing Accuracy:", accuracy_score(y_test, y_pred_test))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_test))
print("Classification Report:\n", classification_report(y_test, y_pred_test))

# Model 3: Decision Tree Regressor
tree_regressor = DecisionTreeRegressor(random_state=42)
tree_regressor.fit(X_train_prepared, y_train)
y_pred_reg = tree_regressor.predict(X_test_prepared)
print("\nDecisionTreeRegressor Results:")
print("MSE:", mean_squared_error(y_test, y_pred_reg))
print("R^2:", r2_score(y_test, y_pred_reg))

# Model 4: Decision Tree Classifier
tree_classifier = DecisionTreeClassifier(random_state=42)
tree_classifier.fit(X_train_prepared, y_train)
y_pred_test = tree_classifier.predict(X_test_prepared)
print("\nDecisionTreeClassifier Results:")
print("Accuracy:", accuracy_score(y_test, y_pred_test))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_test))
print("Classification Report:\n", classification_report(y_test, y_pred_test))

# Model 5: Random Forest Regressor
forest_regressor = RandomForestRegressor(random_state=42)
forest_regressor.fit(X_train_prepared, y_train)
y_pred_reg = forest_regressor.predict(X_test_prepared)
print("\nRandomForestRegressor Results:")
print("MSE:", mean_squared_error(y_test, y_pred_reg))
print("R^2:", r2_score(y_test, y_pred_reg))

# Model 6: Random Forest Classifier
forest_classifier = RandomForestClassifier(random_state=42)
forest_classifier.fit(X_train_prepared, y_train)
y_pred_class = forest_classifier.predict(X_test_prepared)
print("\nRandomForestClassifier Results:")
print("Accuracy:", accuracy_score(y_test, y_pred_class))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_class))

# Save the best model (Logistic Regression pipeline as example)
best_pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ('classifier', logistic_classifier)
])
joblib.dump(best_pipeline, 'best_pipeline.pkl')
