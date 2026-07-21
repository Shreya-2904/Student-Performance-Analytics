import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

import joblib
# Load cleaned dataset
df = pd.read_csv("data/student_cleaned.csv")
encoder = LabelEncoder()
categorical_columns = df.select_dtypes(include=["object", "string"]).columns
for column in categorical_columns:
    df[column] = encoder.fit_transform(df[column])

#features and target
X = df.drop("Exam_Score", axis=1)

y = df["Exam_Score"]
print("Features shape:", X.shape)
print("Target shape:", y.shape)
#train-test split 
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)
# -----------------------------
# Linear Regression
# -----------------------------

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)
linear_mae = mean_absolute_error(y_test, linear_predictions)
linear_rmse = np.sqrt(
    mean_squared_error(y_test, linear_predictions)
)

linear_r2 = r2_score(
    y_test,
    linear_predictions,
)

print("\n========== Linear Regression ==========")
print(f"MAE  : {linear_mae:.2f}")
print(f"RMSE : {linear_rmse:.2f}")
print(f"R²   : {linear_r2:.4f}")

# -----------------------------
# Decision Tree
# -----------------------------

decision_tree = DecisionTreeRegressor(random_state=42)

decision_tree.fit(X_train, y_train)

tree_predictions = decision_tree.predict(X_test)

tree_mae = mean_absolute_error(y_test, tree_predictions)

tree_rmse = np.sqrt(
    mean_squared_error(y_test, tree_predictions)
)

tree_r2 = r2_score(y_test, tree_predictions)

print("\n========== Decision Tree ==========")
print(f"MAE  : {tree_mae:.2f}")
print(f"RMSE : {tree_rmse:.2f}")
print(f"R²   : {tree_r2:.4f}")

# -----------------------------
# Random Forest
# -----------------------------

random_forest = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
)

random_forest.fit(X_train, y_train)

forest_predictions = random_forest.predict(X_test)

forest_mae = mean_absolute_error(y_test, forest_predictions)
forest_rmse = np.sqrt(
    mean_squared_error(y_test, forest_predictions)
)

forest_r2 = r2_score(y_test, forest_predictions)

print("\n========== Random Forest ==========")
print(f"MAE  : {forest_mae:.2f}")
print(f"RMSE : {forest_rmse:.2f}")
print(f"R²   : {forest_r2:.4f}")

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "MAE": [
        linear_mae,
        tree_mae,
        forest_mae
    ],
    "RMSE": [
        linear_rmse,
        tree_rmse,
        forest_rmse
    ],
    "R2 Score": [
        linear_r2,
        tree_r2,
        forest_r2
    ]
})

print("\n========== Model Comparison ==========\n")
print(results)
joblib.dump(linear_model, "models/linear_regression_model.pkl")

print("\n✅ Best model (Linear Regression) saved successfully!")
