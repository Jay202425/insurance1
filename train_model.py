import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import pickle

# Load data
df = pd.read_csv("insurance_premium_correct - insurance_premium (2) (2) (4) (1).csv")
print("Dataset shape:", df.shape)

# --- Detect hidden clusters (e.g. smoker vs non-smoker) ---
# Charges have distinct bands: use residuals from a simple age-based model to split
from sklearn.linear_model import LinearRegression
simple = LinearRegression().fit(df[["age"]], df["charges"])
df["residual"] = df["charges"] - simple.predict(df[["age"]])

km = KMeans(n_clusters=2, random_state=42, n_init=10)
df["cluster"] = km.fit_predict(df[["residual", "bmi"]])

# Label so cluster with higher mean charges = "high_risk"
cluster_means = df.groupby("cluster")["charges"].mean()
high_cluster = cluster_means.idxmax()
df["high_risk"] = (df["cluster"] == high_cluster).astype(int)
print(f"\nCluster analysis: {df['high_risk'].sum()} high-risk, {(~df['high_risk'].astype(bool)).sum()} low-risk")
print(f"High-risk mean charges: ${df.loc[df['high_risk']==1, 'charges'].mean():,.0f}")
print(f"Low-risk  mean charges: ${df.loc[df['high_risk']==0, 'charges'].mean():,.0f}")

# Save the KMeans model for Streamlit
kmeans_model = km
simple_model = simple

# --- Feature Engineering ---
def engineer_features(data, simple_mod, km_mod, high_clust):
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
    # Cluster-derived high_risk
    resid = feat[["age"]].values
    pred_simple = simple_mod.predict(resid)
    residuals = feat["charges"].values - pred_simple if "charges" in feat.columns else np.zeros(len(feat))
    return feat

def add_high_risk(data_X, age_vals, bmi_vals, simple_mod, km_mod, high_clust, charges=None):
    """Add high_risk feature for prediction (no ground-truth charges available)."""
    feat = data_X.copy()
    # For new data without charges, use the KMeans on (residual_estimate, bmi)
    # We approximate residual as 0 for new predictions and just use bmi pattern
    if charges is not None:
        pred_simple = simple_mod.predict(age_vals.values.reshape(-1, 1))
        residuals = charges.values - pred_simple
    else:
        residuals = np.zeros(len(feat))
    cluster_input = np.column_stack([residuals, bmi_vals.values])
    clusters = km_mod.predict(cluster_input)
    feat["high_risk"] = (clusters == high_clust).astype(int)
    return feat

feature_cols = [
    "age", "bmi", "children",
    "age2", "bmi2", "age_bmi", "age_children", "bmi_children",
    "bmi_over30", "age_bmi_over30", "age_bin_40plus", "age_bin_50plus",
    "high_risk",
]

# Build feature set
df_feat = df.copy()
df_feat["age2"] = df_feat["age"] ** 2
df_feat["bmi2"] = df_feat["bmi"] ** 2
df_feat["age_bmi"] = df_feat["age"] * df_feat["bmi"]
df_feat["age_children"] = df_feat["age"] * df_feat["children"]
df_feat["bmi_children"] = df_feat["bmi"] * df_feat["children"]
df_feat["bmi_over30"] = (df_feat["bmi"] >= 30).astype(int)
df_feat["age_bmi_over30"] = df_feat["age"] * df_feat["bmi_over30"]
df_feat["age_bin_40plus"] = (df_feat["age"] >= 40).astype(int)
df_feat["age_bin_50plus"] = (df_feat["age"] >= 50).astype(int)

X = df_feat[feature_cols]
y = df["charges"]
y_log = np.log1p(y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
_, _, y_log_train, y_log_test = train_test_split(X, y_log, test_size=0.2, random_state=42)

results = {}

# --- Model 1: XGBoost ---
xgb = XGBRegressor(
    n_estimators=500, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=1, reg_lambda=5,
    random_state=42,
)
xgb.fit(X_train, y_train)
pred = xgb.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)
results["XGBoost"] = (rmse, r2)
print(f"\nXGBoost              -> Test RMSE: {rmse:.2f}, R²: {r2:.4f}")

# --- Model 2: XGBoost on log(charges) ---
xgb_log = XGBRegressor(
    n_estimators=500, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=1, reg_lambda=5,
    random_state=42,
)
xgb_log.fit(X_train, y_log_train)
pred_log = xgb_log.predict(X_test)
pred_actual = np.expm1(pred_log)
rmse = np.sqrt(mean_squared_error(y_test, pred_actual))
r2 = r2_score(y_test, pred_actual)
results["XGBoost (log)"] = (rmse, r2)
print(f"XGBoost (log target) -> Test RMSE: {rmse:.2f}, R²: {r2:.4f}")

# --- Model 3: Gradient Boosting ---
gb = GradientBoostingRegressor(
    n_estimators=500, max_depth=5, learning_rate=0.05,
    subsample=0.8, min_samples_leaf=5, random_state=42,
)
gb.fit(X_train, y_train)
pred = gb.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)
results["GB"] = (rmse, r2)
print(f"Gradient Boosting    -> Test RMSE: {rmse:.2f}, R²: {r2:.4f}")

# --- Model 4: Stacking Ensemble ---
stacking = StackingRegressor(
    estimators=[
        ("xgb", XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, reg_lambda=5, random_state=42)),
        ("gb", GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                          subsample=0.8, min_samples_leaf=5, random_state=42)),
        ("rf", RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_leaf=3, random_state=42)),
    ],
    final_estimator=Ridge(alpha=10),
    cv=5,
)
stacking.fit(X_train, y_train)
pred = stacking.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)
results["Stacking"] = (rmse, r2)
print(f"Stacking Ensemble    -> Test RMSE: {rmse:.2f}, R²: {r2:.4f}")

# Pick best model by test RMSE
best_name = min(results, key=lambda k: results[k][0])
print(f"\n*** Best model: {best_name} (Test RMSE: {results[best_name][0]:.2f}, R²: {results[best_name][1]:.4f}) ***")

all_models = {
    "XGBoost": ("direct", xgb),
    "XGBoost (log)": ("log", xgb_log),
    "GB": ("direct", gb),
    "Stacking": ("direct", stacking),
}

mode, best_model = all_models[best_name]

with open("model.pkl", "wb") as f:
    pickle.dump({
        "model": best_model,
        "name": best_name,
        "mode": mode,
        "feature_cols": feature_cols,
        "simple_model": simple_model,
        "kmeans_model": kmeans_model,
        "high_cluster": high_cluster,
    }, f)

print("Model saved to model.pkl")
