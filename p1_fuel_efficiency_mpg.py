"""
Project 1: Vehicle fuel-efficiency (MPG) predictor
Data   : Auto MPG data, 398 cars (seaborn-data repo on GitHub, downloaded automatically)
Goal   : predict mpg from engine/vehicle specs, compare models, find what drives mpg.
Run    : python p1_fuel_efficiency_mpg.py        ->  results_p1/
"""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv"
OUT = "results_p1"; os.makedirs(OUT, exist_ok=True)
SEED = 42

df = pd.read_csv(URL)
print("Rows:", len(df), "| missing horsepower:", df["horsepower"].isna().sum())

num = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
cat = ["origin"]
X, y = df[num + cat], df["mpg"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

pre = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
models = {
    "Ridge (linear)": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=SEED),
    "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
}
rows, fitted = [], {}
cv = KFold(5, shuffle=True, random_state=SEED)
for name, mdl in models.items():
    pipe = Pipeline([("pre", pre), ("model", mdl)])
    cv_r2 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="r2").mean()
    pipe.fit(X_tr, y_tr); p = pipe.predict(X_te)
    rows.append({"Model": name, "CV R2": round(cv_r2, 3), "Test R2": round(r2_score(y_te, p), 3),
                 "Test MAE": round(mean_absolute_error(y_te, p), 2),
                 "Test RMSE": round(float(np.sqrt(mean_squared_error(y_te, p))), 2)})
    fitted[name] = (pipe, p)
res = pd.DataFrame(rows); print("\n", res.to_string(index=False)); res.to_csv(f"{OUT}/model_comparison.csv", index=False)

best = res.sort_values("Test R2").iloc[-1]["Model"]; pipe, pred = fitted[best]
print("\nBest model:", best)

# Parity plot
plt.figure(figsize=(4.5, 4.5)); plt.scatter(y_te, pred, s=18)
lim = [y.min(), y.max()]; plt.plot(lim, lim, "k--", lw=1)
plt.xlabel("Actual mpg"); plt.ylabel("Predicted mpg"); plt.title(f"{best}: actual vs predicted")
plt.tight_layout(); plt.savefig(f"{OUT}/parity.png", dpi=200); plt.close()

# Permutation importance on the ORIGINAL columns (what matters most?)
imp = permutation_importance(pipe, X_te, y_te, n_repeats=30, random_state=SEED)
imp = pd.Series(imp.importances_mean, index=X.columns).sort_values()
imp.plot.barh(figsize=(5, 3.5), title="Permutation importance (drop in R2)")
plt.tight_layout(); plt.savefig(f"{OUT}/importance.png", dpi=200); plt.close()
print("\nMost important features:\n", imp.sort_values(ascending=False).round(3).to_string())

# Use it: predict a hypothetical car
car = pd.DataFrame([{"cylinders": 4, "displacement": 120, "horsepower": 95, "weight": 2400,
                     "acceleration": 15, "model_year": 80, "origin": "japan"}])
print("\nPredicted mpg for a 4-cyl, 2400 lb Japanese car (1980):", round(float(pipe.predict(car)[0]), 1))
