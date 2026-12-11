# utils.py - small helper functions used by all the tasks
import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.utils import resample

# the raw (unclean) English file of the Kaggle dataset: 8,248 rows, 15 columns
RAW_PATH = "data/raw.csv"
KAGGLE_FILE = "UsedCarsSA_Unclean_EN.csv"
NUM_COLS = ["Year", "Engine_Size", "Mileage", "Price"]
CAT_COLS = ["Type", "Region", "Make", "Gear_Type", "Origin", "Options", "Color", "Fuel_Type", "Negotiable"]

# make sure the output folders exist (git does not keep empty folders)
for folder in ["data", "figures", "models", "results"]:
    os.makedirs(folder, exist_ok=True)


def load_data():
    """load the raw csv (download it from kaggle the first time)"""
    if not os.path.exists(RAW_PATH):
        import kagglehub
        folder = kagglehub.dataset_download("turkibintalib/saudi-arabia-used-cars-dataset")
        pd.read_csv(os.path.join(folder, KAGGLE_FILE)).to_csv(RAW_PATH, index=False)
    return pd.read_csv(RAW_PATH, dtype={"Negotiable": str})


def load_split():
    """read train/test made by task1. Negotiable is read as text ("True"/"False"),
    otherwise pandas turns it back into a bool and the app (JSON text) would not match"""
    train = pd.read_csv("data/train.csv", dtype={"Negotiable": str})
    test = pd.read_csv("data/test.csv", dtype={"Negotiable": str})
    return train, test


def fix_negotiable(value):
    """the app may receive true / "true" / "False" ... -> always "True" or "False" """
    return "True" if str(value).strip().lower() in ("true", "1", "yes") else "False"


def clean_data(df):
    """only row-level cleaning (nothing is learned from the data here),
    so it is safe to do before the train/test split.
    Missing values are NOT filled here: they are filled inside the model pipeline,
    which learns the fill values from the training data only."""
    df = df.copy()
    # Link is only an ID of the ad, Condition is "Used" for every car -> no information
    df = df.drop(columns=["Link", "Condition"], errors="ignore")
    # the same ad posted twice (same values, different link)
    df = df.drop_duplicates()
    # Price is text: "Negotiable" means the seller did not write a price -> missing (NaN)
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df.loc[df["Price"] == 0, "Price"] = np.nan          # one ad with price 0 = no price
    df["Negotiable"] = df["Negotiable"].map(fix_negotiable)
    # impossible / extreme values
    df = df[(df["Year"] >= 1990) & (df["Year"] <= 2026)]
    df = df[df["Mileage"] <= 1_000_000]
    df = df[df["Engine_Size"].isna() | df["Engine_Size"].between(0.8, 9)]
    return df.reset_index(drop=True)


def make_preprocessor(num_cols, cat_cols):
    """numbers: fill missing with the median (+ a 0/1 "was missing" column) and scale.
    categories: fill missing with the word "Missing" and one-hot encode.
    Everything is fitted on the training data only (inside the Pipeline)."""
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                         ("scale", StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])


class BalancedMLP(BaseEstimator, ClassifierMixin):
    """MLPClassifier has no class_weight option. This wrapper copies rows of the
    small classes inside fit(), so in Grid Search the oversampling happens only on
    the training part of every fold (the validation fold is never oversampled)."""

    def __init__(self, hidden_layer_sizes=(50,), alpha=0.0001, max_iter=1000,
                 early_stopping=True, random_state=42):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.max_iter = max_iter
        self.early_stopping = early_stopping
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        biggest = pd.Series(y).value_counts().max()
        idx = []
        for c in np.unique(y):
            rows = np.where(y == c)[0]
            idx.extend(resample(rows, replace=True, n_samples=biggest, random_state=self.random_state))
        idx = np.array(idx)
        self.mlp_ = MLPClassifier(hidden_layer_sizes=self.hidden_layer_sizes, alpha=self.alpha,
                                  max_iter=self.max_iter, early_stopping=self.early_stopping,
                                  random_state=self.random_state)
        self.mlp_.fit(X[idx], y[idx])
        self.classes_ = self.mlp_.classes_
        return self

    def predict(self, X):
        return self.mlp_.predict(X)

    def predict_proba(self, X):
        return self.mlp_.predict_proba(X)
