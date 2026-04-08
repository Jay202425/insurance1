import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Insurance Premium Predictor", layout="wide")

# Load model and data
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv("insurance_premium_correct - insurance_premium (2) (2) (4) (1).csv")

bundle = load_model()
model = bundle["model"]
model_name = bundle["name"]
mode = bundle["mode"]
feature_cols = bundle["feature_cols"]
simple_model = bundle["simple_model"]
kmeans_model = bundle["kmeans_model"]
high_cluster = bundle["high_cluster"]

df = load_data()

def build_features(data, charges=None):
    """Build feature DataFrame from raw inputs."""
    feat = data.copy()
    feat["age2"] = feat["age"] ** 2
    feat["bmi2"] = feat["bmi"] ** 2
    feat["age_bmi"] = feat["age"] * feat["bmi"]
    feat["age_children"] = feat["age"] * feat["children"]
    feat["bmi_children"] = feat["bmi"] * feat["children"]
    feat["bmi_over30"] = (feat["bmi"] >= 30).astype(int)
    feat["age_bmi_over30"] = feat["age"] * feat["bmi_over30"]
    feat["age_bin_40plus"] = (feat["age"] >= 40).astype(int)
    feat["age_bin_50plus"] = (feat["age"] >= 50).astype(int)
    # Cluster-based high_risk
    pred_simple = simple_model.predict(feat[["age"]].values)
    if charges is not None:
        residuals = charges.values - pred_simple
    else:
        residuals = np.zeros(len(feat))
    cluster_input = np.column_stack([residuals, feat["bmi"].values])
    clusters = kmeans_model.predict(cluster_input)
    feat["high_risk"] = (clusters == high_cluster).astype(int)
    return feat[feature_cols]

# Build features for the full dataset
X = build_features(df[["age", "bmi", "children"]], charges=df["charges"])
y = df["charges"]
y_log = np.log1p(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

if mode == "log":
    _, _, y_log_train, y_log_test = train_test_split(X, y_log, test_size=0.2, random_state=42)
    y_pred_test = np.expm1(model.predict(X_test))
else:
    y_pred_test = model.predict(X_test)

# Sidebar - prediction inputs
st.sidebar.header("Predict Insurance Premium")
age = st.sidebar.slider("Age", 18, 64, 30)
bmi = st.sidebar.slider("BMI", 15.0, 55.0, 30.0, step=0.1)
children = st.sidebar.slider("Number of Children", 0, 5, 0)

if st.sidebar.button("Predict", type="primary"):
    input_df = pd.DataFrame({"age": [age], "bmi": [bmi], "children": [children]})
    input_feat = build_features(input_df)
    if mode == "log":
        prediction = np.expm1(model.predict(input_feat))[0]
    else:
        prediction = model.predict(input_feat)[0]
    st.sidebar.success(f"Predicted Premium: **${prediction:,.2f}**")

# Main content
st.title("Insurance Premium Regression Model")
st.markdown(f"**Best Model:** {model_name}")

# Metrics row
col1, col2, col3 = st.columns(3)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
test_r2 = r2_score(y_test, y_pred_test)
test_mae = mean_absolute_error(y_test, y_pred_test)
col1.metric("Test RMSE", f"${test_rmse:,.2f}")
col2.metric("Test R² Score", f"{test_r2:.4f}")
col3.metric("Test MAE", f"${test_mae:,.2f}")

st.divider()

# Charts
left, right = st.columns(2)

with left:
    st.subheader("Actual vs Predicted")
    fig1 = px.scatter(
        x=y_test, y=y_pred_test,
        labels={"x": "Actual Charges ($)", "y": "Predicted Charges ($)"},
    )
    mn, mx = min(y_test.min(), y_pred_test.min()), max(y_test.max(), y_pred_test.max())
    fig1.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", name="Ideal", line=dict(dash="dash", color="red")))
    fig1.update_layout(height=400)
    st.plotly_chart(fig1, use_container_width=True)

with right:
    st.subheader("Residuals Distribution")
    residuals = y_test.values - y_pred_test
    fig2 = px.histogram(x=residuals, nbins=30, labels={"x": "Residual ($)"})
    fig2.update_layout(height=400)
    st.plotly_chart(fig2, use_container_width=True)

# Feature vs Charges scatter plots
st.subheader("Feature vs Charges")
feat_col1, feat_col2, feat_col3 = st.columns(3)
for col, feat in zip([feat_col1, feat_col2, feat_col3], ["age", "bmi", "children"]):
    with col:
        fig = px.scatter(df, x=feat, y="charges", opacity=0.5, labels={"charges": "Charges ($)"})
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

# Data table
with st.expander("View Raw Data"):
    st.dataframe(df, use_container_width=True)
