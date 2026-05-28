# =========================================================
# RANDOM FOREST REGRESSOR TRAINING SCRIPT
# =========================================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    r2_score
)

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("data/diabetes.csv")

print(df.head())

# =========================================================
# FEATURES & TARGET
# =========================================================

X = df.drop("Outcome", axis=1)

y = df["Outcome"]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# MODEL
# =========================================================

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)

# =========================================================
# TRAIN MODEL
# =========================================================

model.fit(X_train, y_train)

# =========================================================
# PREDICTIONS
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# EVALUATION
# =========================================================

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)

print("R2 Score:", r2)

# =========================================================
# SAVE MODEL
# =========================================================

joblib.dump(
    model,
    "models/random_forest_model.pkl"
)

print("Model Saved Successfully!")