# Task 2 - Price prediction
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["savefig.dpi"] = 200
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from utils import make_preprocessor, load_split

train, test = load_split()

# Decision about the cars without a price ("Negotiable"): the real price is not
# written, so there is nothing to learn from -> they are removed for regression.
# (we do not fill a target with a guess: that would train the model on made-up prices)
train = train[train["Price"].notna()]
test = test[test["Price"].notna()]
print("train:", len(train), "test:", len(test))

# features: everything except Price. Negotiable is dropped because after removing
# the cars without a price it is always False, so it carries no information.
# Missing Engine_Size / Origin / Options / Gear_Type are filled inside the pipeline.
num = ["Year", "Engine_Size", "Mileage"]
cat = ["Type", "Region", "Make", "Gear_Type", "Origin", "Options", "Color", "Fuel_Type"]
X_train, X_test = train[num + cat], test[num + cat]

# price is very skewed so I train on log(price) and convert back when evaluating
y_train = np.log1p(train["Price"])
y_test = test["Price"]

models = {
    "Linear Regression": (LinearRegression(),
                          {"fit_intercept": [True, False]}),
    "Decision Tree": (DecisionTreeRegressor(random_state=42),
                      {"max_depth": [5, 10, 20, None], "min_samples_leaf": [1, 5, 10]}),
    "Random Forest": (RandomForestRegressor(random_state=42, n_jobs=-1),
                      {"n_estimators": [100, 200], "max_depth": [20, None], "min_samples_leaf": [1, 3]}),
    "SVR": (SVR(kernel="rbf"),
            {"C": [0.3, 1, 3, 10], "epsilon": [0.05, 0.1]}),
    "MLP": (MLPRegressor(max_iter=1000, early_stopping=True, random_state=42),
            {"hidden_layer_sizes": [(50,), (100,)], "alpha": [0.0001, 0.01, 1.0]}),
}

results, fitted = [], {}
for name, (model, grid) in models.items():
    print("training", name, "...")
    pipe = Pipeline([("prep", make_preprocessor(num, cat)), ("model", model)])
    param_grid = {"model__" + k: v for k, v in grid.items()}
    gs = GridSearchCV(pipe, param_grid, cv=3, scoring="neg_mean_squared_error", n_jobs=-1)
    gs.fit(X_train, y_train)

    pred = np.expm1(gs.predict(X_test))          # back to SAR
    mse = mean_squared_error(y_test, pred)
    results.append({"Model": name,
                    "CV RMSE (log)": np.sqrt(-gs.best_score_),   # used to choose the best model
                    "MAE": mean_absolute_error(y_test, pred),
                    "MSE": mse, "RMSE": np.sqrt(mse), "R2": r2_score(y_test, pred),
                    "Best params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()}})
    fitted[name] = (gs.best_estimator_, pred)

# the best model is chosen with the cross-validation score on the TRAIN set,
# not with the test set (the test set is only used once, for the final report)
res = pd.DataFrame(results).sort_values("CV RMSE (log)")
pd.set_option("display.width", 200)
print(res.to_string(index=False))
res.to_csv("results/regression_results.csv", index=False)

best_name = res.iloc[0]["Model"]
print("\nBest model (lowest CV error):", best_name)
joblib.dump(fitted[best_name][0], "models/best_regression.pkl", compress=3)

# figure: test metrics of all models
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
r = res.sort_values("R2")
ax[0].barh(r["Model"], r["R2"], color="steelblue"); ax[0].set_title("R² on test set"); ax[0].set_xlim(0, 1)
ax[1].barh(r["Model"], r["MAE"], color="indianred"); ax[1].set_title("MAE on test set (SAR)")
plt.tight_layout(); plt.savefig("figures/regression_models.png"); plt.close()

# error analysis: the 10 worst predictions of the best model
err = test.copy()
err["Predicted"] = fitted[best_name][1].round(0)
err["Error"] = (err["Predicted"] - err["Price"]).abs()
worst = err.sort_values("Error", ascending=False).head(10)[["Make", "Type", "Year", "Mileage", "Price", "Predicted"]]
print("\nWorst predictions:")
print(worst)
worst.to_csv("results/regression_worst_predictions.csv", index=False)
