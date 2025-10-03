import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error

# === Paths ===
data_path = os.path.join("data", "engineered_data.csv")
plots_dir = "plots"
os.makedirs(plots_dir, exist_ok=True)

# === Load Engineered Data ===
df = pd.read_csv(data_path, parse_dates=["date"])

# === Add promotion feature if missing ===
if "promotion_flag" not in df.columns:
    np.random.seed(42)
    df["promotion_flag"] = np.random.randint(0, 2, size=len(df))

# === Feature Engineering for Time-Series ===
# Numeric representation of date as trend feature
df["time_index"] = np.arange(len(df))  # 0,1,2,... for trend

# Features capturing seasonality
seasonal_features = ["month", "weekday", "is_weekend", "holiday_flag", "promotion_flag"]

# === Baseline Linear Regression ===
X_base = df[["time_index"] + seasonal_features]
y = df["sales"]

# Train/Test split (no shuffle for time-series)
X_train, X_test, y_train, y_test = train_test_split(X_base, y, test_size=0.2, shuffle=False)

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
y_pred_linear = linear_model.predict(X_test)

# === Polynomial Regression for Trend ===
poly = PolynomialFeatures(degree=3, include_bias=False)  # cubic trend
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)
y_pred_poly = poly_model.predict(X_test_poly)

# === Evaluation Metrics ===
def evaluate(y_true, y_pred, model_name="Model"):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    print(f"{model_name} -> RMSE: {rmse:.2f}, MAE: {mae:.2f}")

evaluate(y_test, y_pred_linear, "Linear Regression")
evaluate(y_test, y_pred_poly, "Polynomial Regression (Trend + Seasonality)")

# === Plot Predictions vs Actual ===
plt.figure(figsize=(14,6))
plt.plot(df["date"][-len(y_test):], y_test, label="Actual Sales", color="blue")
plt.plot(df["date"][-len(y_test):], y_pred_linear, label="Linear Regression", color="orange")
plt.plot(df["date"][-len(y_test):], y_pred_poly, label="Polynomial Regression", color="green")
plt.title("Time Series Regression: Trend + Seasonality")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plot_file = os.path.join(plots_dir, "time_series_regression.png")
plt.savefig(plot_file, dpi=300)
plt.show()
print(f"✅ Plot saved to {plot_file}")
