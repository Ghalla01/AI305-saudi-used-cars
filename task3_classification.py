# Task 3 - Classification (two targets: Gear_Type and Origin)
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["savefig.dpi"] = 200
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)
from utils import make_preprocessor, load_split, BalancedMLP

train, test = load_split()

all_num = ["Year", "Engine_Size", "Mileage", "Price"]
all_cat = ["Type", "Region", "Make", "Gear_Type", "Origin", "Options", "Color", "Fuel_Type", "Negotiable"]
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
summary = {}

for target in ["Gear_Type", "Origin"]:
    print("\n==================== target:", target, "====================")
    print(train[target].value_counts())

    # inputs = all the other features
    cat = [c for c in all_cat if c != target]
    num = all_num
    # a car whose target is missing cannot be used to train or to test this target
    tr_t = train[train[target].notna()]
    te_t = test[test[target].notna()]
    print("rows without", target, "removed:", len(train) - len(tr_t), "(train),", len(test) - len(te_t), "(test)")
    # missing Price (negotiable cars) and other missing inputs are filled inside the pipeline;
    # the Negotiable column tells the model that the price was not written
    X_train, y_train = tr_t[num + cat], tr_t[target]
    X_test, y_test = te_t[num + cat], te_t[target]

    # class imbalance: class_weight="balanced" for the first four models,
    # the MLP oversamples the small classes inside fit() (see BalancedMLP in utils.py)
    models = {
        "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                                {"C": [0.1, 1, 10]}),
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=42),
                          {"max_depth": [5, 10, 20, None], "min_samples_leaf": [1, 5, 10]}),
        "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
                          {"n_estimators": [100, 200], "max_depth": [20, None], "min_samples_leaf": [1, 3]}),
        "SVM": (SVC(kernel="rbf", class_weight="balanced"),
                {"C": [0.3, 1, 3, 10]}),
        "MLP": (BalancedMLP(max_iter=1000, early_stopping=True, random_state=42),
                {"hidden_layer_sizes": [(50,), (100,)], "alpha": [0.0001, 0.01]}),
    }

    results, fitted = [], {}
    for name, (model, grid) in models.items():
        print("training", name, "...")
        pipe = Pipeline([("prep", make_preprocessor(num, cat)), ("model", model)])
        param_grid = {"model__" + k: v for k, v in grid.items()}
        gs = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        gs.fit(X_train, y_train)

        pred = gs.predict(X_test)
        results.append({
            "Model": name,
            "CV macro-F1": gs.best_score_,            # used to choose the best model
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, average="macro", zero_division=0),
            "Recall": recall_score(y_test, pred, average="macro", zero_division=0),
            "F1": f1_score(y_test, pred, average="macro"),
            "Best params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()}})
        fitted[name] = (gs.best_estimator_, pred)

        # confusion matrix picture
        labels = gs.best_estimator_.classes_
        cm = confusion_matrix(y_test, pred, labels=labels)
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(xticks_rotation=30, cmap="Blues")
        plt.title(f"{target} - {name}")
        plt.tight_layout(); plt.savefig(f"figures/cm_{target}_{name.replace(' ', '_')}.png"); plt.close()

    # best model = highest cross-validation macro-F1 on the TRAIN set (not the test set)
    res = pd.DataFrame(results).sort_values("CV macro-F1", ascending=False)
    pd.set_option("display.width", 200)
    print(res.to_string(index=False))
    res.to_csv(f"results/classification_results_{target}.csv", index=False)
    summary[target] = res.set_index("Model")["F1"]

    best_name = res.iloc[0]["Model"]
    best_pred = fitted[best_name][1]
    print("Best model for", target, ":", best_name)
    print(classification_report(y_test, best_pred, zero_division=0))
    joblib.dump(fitted[best_name][0], f"models/best_classification_{target}.pkl", compress=3)

    # error analysis: some wrongly classified test cars
    wrong = te_t[best_pred != y_test].copy()
    wrong["Predicted"] = best_pred[best_pred != y_test]
    print("number of mistakes:", len(wrong))
    print(wrong[["Make", "Type", "Year", target, "Predicted"]].head(10))
    wrong[["Make", "Type", "Year", "Price", target, "Predicted"]].to_csv(
        f"results/classification_mistakes_{target}.csv", index=False)

# figure: test macro-F1 of all classifiers for both targets
pd.DataFrame(summary).plot(kind="bar", figsize=(8, 4), rot=0)
plt.ylabel("macro F1 (test)"); plt.ylim(0, 1); plt.title("Classifiers - macro F1")
plt.tight_layout(); plt.savefig("figures/classification_f1.png"); plt.close()
