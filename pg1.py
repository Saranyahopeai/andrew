import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_excel(r"D:\storage\andrew\insurance.xlsx")

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

# Handle missing values
imputer = SimpleImputer(strategy="mean")
df[:] = imputer.fit_transform(df)

# Features & Target
X = df.drop("charges", axis=1)
y = df["charges"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Models
# -----------------------------
ridge = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=1.0))
])

lasso = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(alpha=0.01))
])

# Train
ridge.fit(X_train, y_train)
lasso.fit(X_train, y_train)

# Predictions
ridge_pred = ridge.predict(X_test)
lasso_pred = lasso.predict(X_test)

# -----------------------------
# Metrics
# -----------------------------
ridge_mae = mean_absolute_error(y_test, ridge_pred)
ridge_r2 = r2_score(y_test, ridge_pred)
ridge_cv = cross_val_score(ridge, X, y, cv=5, scoring="r2").mean()

lasso_mae = mean_absolute_error(y_test, lasso_pred)
lasso_r2 = r2_score(y_test, lasso_pred)
lasso_cv = cross_val_score(lasso, X, y, cv=5, scoring="r2").mean()

# -----------------------------
# Result Table
# -----------------------------
results_df = pd.DataFrame({
    "Model": ["Ridge Regression", "Lasso Regression"],
    "MAE": [ridge_mae, lasso_mae],
    "R2 Score": [ridge_r2, lasso_r2],
    "CV R2 Score": [ridge_cv, lasso_cv],
    "Accuracy (%)": [ridge_r2 * 100, lasso_r2 * 100]
})

print("\nRESULT TABLE:\n")
print(results_df)

# -----------------------------
# Graph 1: Actual vs Predicted (Ridge)
# -----------------------------
plt.figure()
plt.scatter(y_test, ridge_pred)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()])
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Charges (Ridge Regression)")
plt.show()

# -----------------------------
# Graph 2: Model Comparison (R2 Score)
# -----------------------------
plt.figure()
plt.bar(results_df["Model"], results_df["R2 Score"])
plt.xlabel("Model")
plt.ylabel("R2 Score")
plt.title("Ridge vs Lasso Model Comparison")
plt.show()
