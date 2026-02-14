import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
data = fetch_california_housing()
X = data.data        # shape (m, 8)
y = data.target      # shape (m,)

print("X shape:", X.shape)
print("y shape:", y.shape)

# -----------------------------
# 2️⃣ Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 3️⃣ Feature Scaling
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 4️⃣ Initialize Parameters
# -----------------------------
m, n = X_train.shape

w = np.zeros(n)
b = 0

alpha = 0.01
iterations = 1000

# -----------------------------
# 5️⃣ Cost Function
# -----------------------------
def compute_cost(X, y, w, b):
    m = X.shape[0]
    predictions = X @ w + b
    cost = (1/(2*m)) * np.sum((predictions - y)**2)
    return cost

# -----------------------------
# 6️⃣ Gradient Function
# -----------------------------
def compute_gradient(X, y, w, b):
    m = X.shape[0]
    
    predictions = X @ w + b
    error = predictions - y
    
    dj_dw = (1/m) * (X.T @ error)
    dj_db = (1/m) * np.sum(error)
    
    return dj_dw, dj_db

# -----------------------------
# 7️⃣ Gradient Descent
# -----------------------------
for i in range(iterations):
    
    dj_dw, dj_db = compute_gradient(X_train, y_train, w, b)
    
    w = w - alpha * dj_dw
    b = b - alpha * dj_db
    
    if i % 100 == 0:
        cost = compute_cost(X_train, y_train, w, b)
        print(f"Iteration {i}: Cost {cost:.4f}")

print("\nTraining Complete")
print("Final Cost:", compute_cost(X_train, y_train, w, b))
# -----------------------------
# 8️⃣ Evaluate Model
# -----------------------------
def mean_squared_error(X, y, w, b):
    predictions = X @ w + b
    return np.mean((predictions - y)**2)

train_mse = mean_squared_error(X_train, y_train, w, b)
test_mse = mean_squared_error(X_test, y_test, w, b)

print("\nTrain MSE:", train_mse)
print("Test MSE:", test_mse)

