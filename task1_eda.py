# Task 1 - Data Exploration
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["savefig.dpi"] = 200
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import mutual_info_classif
from utils import *

df = load_data()

# ---------- 1. structure ----------
print("shape:", df.shape)          # each row = one used car ad on syarah.com
print(df.head())
df.info()

# ---------- 2. problems in the data (first look) ----------
missing = df.isnull().sum()
print("\nmissing values:\n", missing)
plt.figure(figsize=(5, 3))
missing[missing > 0].sort_values().plot(kind="barh", color="indianred")
plt.title("Missing values per column (raw data)"); plt.xlabel("rows")
plt.tight_layout(); plt.savefig("figures/missing_values.png"); plt.close()
print("duplicated rows (all columns):", df.duplicated().sum())
print("duplicated rows (same ad, different Link):", df.drop(columns="Link").duplicated().sum())
print("Condition values:", df["Condition"].value_counts().to_dict())       # only "Used"
print("Price written as text 'Negotiable':", (df["Price"] == "Negotiable").sum())
print("Negotiable vs Price text:\n", pd.crosstab(df["Negotiable"], df["Price"] == "Negotiable"))

# ---------- 3. descriptive statistics ----------
num = df[NUM_COLS].copy()
num["Price"] = pd.to_numeric(num["Price"], errors="coerce")     # "Negotiable" -> NaN
print("\n", num.describe())
for c in CAT_COLS:
    print(f"\n--- {c} ({df[c].nunique()} values) ---")
    print(df[c].value_counts(normalize=True).head(10).round(3))   # check balance

# implausible values
print("\nEngine_Size < 0.8 or > 9:", ((df.Engine_Size < 0.8) | (df.Engine_Size > 9)).sum())
print("Mileage > 1,000,000:", (df.Mileage > 1_000_000).sum())
print("Year < 1990:", (df.Year < 1990).sum())
print("Price == 0:", (num.Price == 0).sum())
print("0 < Price < 5,000 (suspicious, kept):", ((num.Price > 0) & (num.Price < 5000)).sum())

# ---------- 4. clean + split (split BEFORE any fitting) ----------
df = clean_data(df)
print("\nafter cleaning:", df.shape)
train, test = train_test_split(df, test_size=0.2, random_state=42)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print("train:", train.shape, "test:", test.shape)

# from here only the TRAIN set is used
tr = train[train["Price"].notna()]      # only cars with a written price

# ---------- 5. correlation with price ----------
print("\ncorrelation with Price:\n", tr[NUM_COLS].corr()["Price"])
plt.figure(figsize=(5, 4))
sns.heatmap(tr[NUM_COLS].corr(), annot=True, cmap="Blues")
plt.title("Correlation (numeric)")
plt.tight_layout(); plt.savefig("figures/corr.png"); plt.close()

for c in ["Year", "Engine_Size", "Mileage"]:
    plt.figure(figsize=(5, 4))
    plt.scatter(tr[c], tr["Price"], s=5)
    plt.xlabel(c); plt.ylabel("Price")
    plt.tight_layout(); plt.savefig(f"figures/price_vs_{c}.png"); plt.close()

plt.figure(figsize=(5, 4))
tr["Price"].hist(bins=50)
plt.title("Price distribution")
plt.tight_layout(); plt.savefig("figures/price_hist.png"); plt.close()

# ---------- 6. effect of each categorical feature on price ----------
# all categorical features (Negotiable is handled separately below)
for c in ["Make", "Type", "Region", "Gear_Type", "Origin", "Options", "Color", "Fuel_Type"]:
    g = tr.groupby(c)["Price"].agg(["mean", "median", "count"]).round(0)
    g.sort_values("mean", ascending=False).to_csv(f"results/price_by_{c}.csv")
    if c in ["Make", "Type"]:
        g = g[g["count"] >= 20]          # many rare brands / models: only those with 20+ cars
    print(f"\nmean price by {c} ({tr[c].nunique()} values):")
    print(g.sort_values("mean", ascending=False).head(8))
    print("   ... cheapest:", ", ".join(g.sort_values("mean").head(3).index.astype(str)))

# how much of the price does each feature explain alone? (R2 of the group means, train set)
r2 = {}
for c in ["Make", "Type", "Region", "Gear_Type", "Origin", "Options", "Color", "Fuel_Type"]:
    group_mean = tr.groupby(c)["Price"].transform("mean")
    r2[c] = 1 - ((tr["Price"] - group_mean) ** 2).sum() / ((tr["Price"] - tr["Price"].mean()) ** 2).sum()
for c in ["Year", "Engine_Size", "Mileage"]:
    r2[c] = tr[c].corr(tr["Price"]) ** 2
r2 = pd.Series(r2).sort_values(ascending=False).round(3)
print("\nshare of price variance explained by each feature alone (R2):\n", r2)
r2.to_csv("results/price_variance_explained.csv", header=["R2"])

# Negotiable: on the cars with a price it is always False, so we look at the whole train set
print("\nNegotiable vs price (whole train set):")
print(train.groupby("Negotiable")["Price"].agg(["mean", "median", "count"]).round(0))
print(pd.crosstab(train["Negotiable"], train["Price"].isna(), colnames=["no price"]))

plt.figure(figsize=(6, 4))
sns.boxplot(x="Options", y="Price", data=tr)
plt.tight_layout(); plt.savefig("figures/price_by_options.png"); plt.close()

top_makes = tr["Make"].value_counts().head(10).index
plt.figure(figsize=(8, 4))
sns.boxplot(x="Make", y="Price", data=tr[tr["Make"].isin(top_makes)], order=top_makes)
plt.xticks(rotation=30); plt.title("Price of the 10 most common makes")
plt.tight_layout(); plt.savefig("figures/price_by_make.png"); plt.close()

top_types = tr["Type"].value_counts().head(10).index
plt.figure(figsize=(8, 4))
sns.boxplot(x="Type", y="Price", data=tr[tr["Type"].isin(top_types)], order=top_types)
plt.xticks(rotation=30); plt.title("Price of the 10 most common models (Type)")
plt.tight_layout(); plt.savefig("figures/price_by_type.png"); plt.close()

plt.figure(figsize=(5, 4))
r2.sort_values().plot(kind="barh", color="steelblue")
plt.title("Price variance explained by each feature alone"); plt.xlabel("R²")
plt.tight_layout(); plt.savefig("figures/price_variance_explained.png"); plt.close()

# ---------- 7. each categorical feature as target ----------
# which other features separate its classes best? (mutual information, quick and simple)
# we use the whole train set here (also cars without a price), because these are not price questions.
# mutual information cannot use NaN: missing numbers get the train median, a missing category
# becomes its own code (-1), and rows where the TARGET is missing are left out.
# Note: Negotiable = True means "no price", so the missing Price is expected to win for it.
mi_table = {}
for target in CAT_COLS:
    part = train[train[target].notna()]
    X = part.drop(columns=[target]).copy()
    discrete = []
    for c in X.columns:
        if c in NUM_COLS:
            X[c] = X[c].fillna(train[c].median())
            discrete.append(False)
        else:
            X[c] = X[c].astype("category").cat.codes
            discrete.append(True)
    if target != "Negotiable":
        X["Price_missing"] = part["Price"].isna().astype(int)
        discrete.append(True)
    mi = mutual_info_classif(X, part[target], discrete_features=discrete, random_state=42)
    mi = pd.Series(mi, index=X.columns).sort_values(ascending=False).round(3)
    mi_table[target] = mi
    print(f"\nbest features to predict {target} ({part[target].nunique()} classes, {len(part)} rows):")
    print(mi.head(5))
pd.DataFrame(mi_table).round(3).to_csv("results/mutual_information.csv")
