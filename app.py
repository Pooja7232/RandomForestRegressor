import streamlit as st
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
st.title("Diabetes Progression Prediction")
diabetes = load_diabetes()
data = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
data["target"] = diabetes.target
st.subheader("Dataset")
st.write(data.head())
X = data.drop("target", axis=1)
y = data["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
st.subheader("Model Performance")
st.write("Mean Squared Error:", mse)
st.write("R2 Score:", r2)
st.subheader("Enter Patient Details")
age = st.number_input("Age", value=0.05)
sex = st.number_input("Sex", value=0.05)
bmi = st.number_input("BMI", value=0.05)
bp = st.number_input("Blood Pressure", value=0.05)
s1 = st.number_input("S1", value=0.05)
s2 = st.number_input("S2", value=0.05)
s3 = st.number_input("S3", value=0.05)
s4 = st.number_input("S4", value=0.05)
s5 = st.number_input("S5", value=0.05)
s6 = st.number_input("S6", value=0.05)
input_data = pd.DataFrame({
    "age": [age],
    "sex": [sex],
    "bmi": [bmi],
    "bp": [bp],
    "s1": [s1],
    "s2": [s2],
    "s3": [s3],
    "s4": [s4],
    "s5": [s5],
    "s6": [s6]
})
if st.button("Predict"):
    prediction = model.predict(input_data)
    st.success(f"Predicted Value: {prediction[0]}")