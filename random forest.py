import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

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
# Random Forest Model
# -----------------------------
rf = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_split=5,
    random_state=42
)

# Train model
rf.fit(X_train, y_train)

# Predictions
rf_pred = rf.predict(X_test)

# -----------------------------
# Evaluation Metrics
# -----------------------------
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_r2 = r2_score(y_test, rf_pred)
rf_cv = cross_val_score(rf, X, y, cv=5, scoring="r2").mean()

print("Random Forest Results")
print("---------------------")
print("MAE:", rf_mae)
print("R2 Score:", rf_r2)
print("CV R2 Score:", rf_cv)
print("Accuracy (%):", rf_r2 * 100)

# -----------------------------
# Result Table
# -----------------------------
results_df = pd.DataFrame({
    "Model": ["Random Forest"],
    "MAE": [rf_mae],
    "R2 Score": [rf_r2],
    "CV R2 Score": [rf_cv],
    "Accuracy (%)": [rf_r2 * 100]
})

print("\nRESULT TABLE:\n")
print(results_df)

# -----------------------------
# Graph: Actual vs Predicted
# -----------------------------
plt.figure()
plt.scatter(y_test, rf_pred)
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()]
)
plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title("Actual vs Predicted Charges (Random Forest)")
plt.show()
