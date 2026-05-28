import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
st.set_page_config(
    page_title="Random Forest Regression Dashboard",
    layout="wide"
)
st.markdown("""
<style>
/* Main Background */
.stApp {
    background-color: #F4F9FF;
}
/* DataFrame Background */
[data-testid="stDataFrame"] {
    background-color: white;
}
/* Main Title */
.main-title {
    font-size: 45px;
    font-weight: bold;
    color: #0B3C91;
}
/* Subtitle */
.sub-title {
    font-size: 28px;
    font-weight: bold;
    color: #1D3557;
    margin-top: 20px;
}
/* Cards */
.card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 2px 10px rgba(0,0,0,0.1);
    text-align: center;
}
/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: white;
}
/* Button */
.stButton>button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    border: none;
    font-size: 18px;
}
.stButton>button:hover {
    background-color: #1D4ED8;
    color: white;
}
/* Metric */
.metric-text {
    font-size: 28px;
    font-weight: bold;
    color: #0F172A;
}
</style>
""", unsafe_allow_html=True)
st.sidebar.title("Random Forest Parameters")
test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.5,
    0.2
)
n_estimators = st.sidebar.slider(
    "Number of Trees",
    10,
    500,
    100
)
max_depth = st.sidebar.slider(
    "Max Depth",
    1,
    50,
    10
)
min_samples_split = st.sidebar.slider(
    "Min Samples Split",
    2,
    10,
    2
)
min_samples_leaf = st.sidebar.slider(
    "Min Samples Leaf",
    1,
    10,
    1
)
st.markdown(
    '<p class="main-title">'
    'Random Forest Regression on Diabetes Dataset'
    '</p>',
    unsafe_allow_html=True
)
st.write(
    "This application performs Random Forest "
    "Regression on the Diabetes Dataset."
)
df = pd.read_csv("data/diabetes.csv")
st.markdown(
    '<p class="sub-title">Dataset Preview</p>',
    unsafe_allow_html=True
)
st.dataframe(
    df.head(),
    use_container_width=True
)
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="card">
        <h3>Total Rows</h3>
        <p class="metric-text">{df.shape[0]}</p>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="card">
        <h3>Total Columns</h3>
        <p class="metric-text">{df.shape[1]}</p>
    </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown(f"""
    <div class="card">
        <h3>Missing Values</h3>
        <p class="metric-text">
        {df.isnull().sum().sum()}
        </p>
    </div>
    """, unsafe_allow_html=True)
with col4:
    st.markdown(f"""
    <div class="card">
        <h3>Features</h3>
        <p class="metric-text">
        {len(df.columns)-1}
        </p>
    </div>
    """, unsafe_allow_html=True)
col5, col6 = st.columns(2)
with col5:
    st.markdown(
        '<p class="sub-title">Data Types</p>',
        unsafe_allow_html=True
    )
    st.dataframe(
        pd.DataFrame(
            df.dtypes,
            columns=["Data Type"]
        ),
        use_container_width=True
    )
with col6:
    st.markdown(
        '<p class="sub-title">Missing Values</p>',
        unsafe_allow_html=True
    )
    st.dataframe(
        pd.DataFrame(
            df.isnull().sum(),
            columns=["Missing Count"]
        ),
        use_container_width=True
    )
st.markdown(
    '<p class="sub-title">'
    'Statistical Summary'
    '</p>',
    unsafe_allow_html=True
)
st.dataframe(
    df.describe(),
    use_container_width=True
)
st.markdown(
    '<p class="sub-title">'
    'Correlation Heatmap'
    '</p>',
    unsafe_allow_html=True
)
fig, ax = plt.subplots(figsize=(8,4))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap="Blues",
    ax=ax
)
st.pyplot(fig)
st.markdown(
    '<p class="sub-title">'
    'Feature Distribution'
    '</p>',
    unsafe_allow_html=True
)
selected_column = st.selectbox(
    "Select Feature",
    df.columns
)
fig2, ax2 = plt.subplots(figsize=(6,3))
sns.histplot(
    df[selected_column],
    kde=True,
    ax=ax2,
    color="blue"
)
st.pyplot(fig2)
X = df.drop("Outcome", axis=1)
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=42
)
model = RandomForestRegressor(
    n_estimators=n_estimators,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

st.markdown(
    '<p class="sub-title">'
    'Model Evaluation'
    '</p>',
    unsafe_allow_html=True
)

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric("MAE", f"{mae:.4f}")

with m2:
    st.metric("MSE", f"{mse:.4f}")

with m3:
    st.metric("RMSE", f"{rmse:.4f}")

with m4:
    st.metric("R² Score", f"{r2:.4f}")

col7, col8 = st.columns(2)

with col7:

    st.markdown(
        '<p class="sub-title">'
        'Actual vs Predicted'
        '</p>',
        unsafe_allow_html=True
    )

    fig3, ax3 = plt.subplots(figsize=(5,3))

    ax3.scatter(y_test, y_pred)

    ax3.set_xlabel("Actual")

    ax3.set_ylabel("Predicted")

    st.pyplot(fig3)

with col8:

    st.markdown(
        '<p class="sub-title">'
        'Residual Plot'
        '</p>',
        unsafe_allow_html=True
    )

    residuals = y_test - y_pred

    fig4, ax4 = plt.subplots(figsize=(5,3))

    ax4.scatter(y_pred, residuals)

    ax4.axhline(y=0, color='red')

    ax4.set_xlabel("Predicted")

    ax4.set_ylabel("Residuals")

    st.pyplot(fig4)

st.markdown(
    '<p class="sub-title">'
    'Feature Importance'
    '</p>',
    unsafe_allow_html=True
)

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

fig5, ax5 = plt.subplots(figsize=(7,4))

ax5.bar(
    importance['Feature'],
    importance['Importance']
)

plt.xticks(rotation=45)

st.pyplot(fig5)

st.markdown(
    '<p class="sub-title">'
    'Predict Diabetes Outcome'
    '</p>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:

    pregnancies = st.number_input(
        "Pregnancies",
        value=1.0
    )

    glucose = st.number_input(
        "Glucose",
        value=120.0
    )

with c2:

    bloodpressure = st.number_input(
        "Blood Pressure",
        value=70.0
    )

    skinthickness = st.number_input(
        "Skin Thickness",
        value=20.0
    )

with c3:

    insulin = st.number_input(
        "Insulin",
        value=80.0
    )

    bmi = st.number_input(
        "BMI",
        value=25.0
    )

with c4:

    diabetespedigreefunction = st.number_input(
        "Diabetes Pedigree Function",
        value=0.5
    )

    age = st.number_input(
        "Age",
        value=30.0
    )

# =========================================================
# PREDICTION BUTTON
# =========================================================

if st.button("Predict"):

    input_data = pd.DataFrame({

        "Pregnancies": [pregnancies],

        "Glucose": [glucose],

        "BloodPressure": [bloodpressure],

        "SkinThickness": [skinthickness],

        "Insulin": [insulin],

        "BMI": [bmi],

        "DiabetesPedigreeFunction": [
            diabetespedigreefunction
        ],

        "Age": [age]

    })

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Diabetes Outcome: "
        f"{prediction[0]:.4f}"
    )