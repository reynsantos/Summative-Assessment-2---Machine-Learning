import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

df = pd.read_csv("melb_data.csv")

df = df[['Rooms', 'Price']].dropna()

X = df[['Rooms']]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# MODEL 1: LINEAR REGRESSION
# -----------------------------
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
pred_linear = linear_model.predict(X_test)

MAE_linear = mean_absolute_error(y_test, pred_linear)
MSE_linear = mean_squared_error(y_test, pred_linear)

# -----------------------------
# MODEL 2: KNN REGRESSION
# -----------------------------
knn_model = KNeighborsRegressor(n_neighbors=3)
knn_model.fit(X_train, y_train)
pred_knn = knn_model.predict(X_test)

MAE_knn = mean_absolute_error(y_test, pred_knn)
MSE_knn = mean_squared_error(y_test, pred_knn)

# -----------------------------
# PRINT RESULTS
# -----------------------------
print("Linear Regression:")
print("  MAE:", MAE_linear)
print("  MSE:", MSE_linear)

print("\nKNN Regression:")
print("  MAE:", MAE_knn)
print("  MSE:", MSE_knn)

# -----------------------------
# GRAPH: Actual vs Predicted
# -----------------------------
plt.figure(figsize=(8, 6))

plt.scatter(X_test, y_test, label="Actual Prices")
plt.scatter(X_test, pred_linear, label="Linear Prediction")
plt.scatter(X_test, pred_knn, label="KNN Prediction")

plt.xlabel("Rooms")
plt.ylabel("Price")
plt.title("Actual vs Predicted Prices (Linear vs KNN)")
plt.legend()
plt.show()
