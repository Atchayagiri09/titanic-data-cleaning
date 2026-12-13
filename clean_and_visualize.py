"""
Data Cleaning & Visualization Pipeline
Usage: python clean_and_visualize.py your_data.csv
Outputs: cleaned_data.csv + charts in ./outputs/
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


# ---------- 1. LOAD & PROFILE ----------
path = sys.argv[1] if len(sys.argv) > 1 else "data.csv"
df = pd.read_csv(path)
print("Shape:", df.shape)
print(df.dtypes, "\n")
print("Missing values per column:\n", df.isna().sum(), "\n")
print("Duplicate rows:", df.duplicated().sum())

raw_missing = df.isna().mean().sort_values(ascending=False)

# Chart: missing values before cleaning
if raw_missing.max() > 0:
    plt.figure(figsize=(8, 5))
    raw_missing[raw_missing > 0].plot.barh(color="tomato")
    plt.title("Share of missing values by column (raw data)")
    plt.xlabel("Fraction missing")
    save("01_missing_before.png")

# ---------- 2. CLEAN ----------
# Tidy column names
df.columns = (
    df.columns.str.strip().str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
)

# Strip whitespace in text columns
for c in df.select_dtypes(include="object"):
    df[c] = df[c].str.strip()

# Duplicates
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows")

# Drop columns that are mostly empty (>50% missing)
too_empty = df.columns[df.isna().mean() > 0.5]
df = df.drop(columns=too_empty)
print("Dropped columns (>50% missing):", list(too_empty))

# Fill remaining missing values
num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(exclude=np.number).columns
for c in num_cols:
    df[c] = df[c].fillna(df[c].median())
for c in cat_cols:
    if df[c].isna().any():
        mode = df[c].mode()
        df[c] = df[c].fillna(mode.iloc[0] if not mode.empty else "Unknown")

# ---------- 3. OUTLIERS (IQR method) ----------
df_before_outliers = df.copy()
for c in [c for c in num_cols if c not in ("passengerid", "survived", "pclass", "sibsp", "parch")]:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = ((df[c] < low) | (df[c] > high)).sum()
    if n_out:
        print(f"{c}: {n_out} outliers capped to [{low:.2f}, {high:.2f}]")
    df[c] = df[c].clip(low, high)  # winsorize instead of deleting rows

# Chart: boxplots before vs after (first few numeric columns)
show = list(num_cols[:4])
if show:
    fig, axes = plt.subplots(2, len(show), figsize=(4 * len(show), 7), squeeze=False)
    for i, c in enumerate(show):
        sns.boxplot(y=df_before_outliers[c], ax=axes[0, i], color="salmon")
        axes[0, i].set_title(f"{c} (before)")
        sns.boxplot(y=df[c], ax=axes[1, i], color="seagreen")
        axes[1, i].set_title(f"{c} (after)")
    save("02_outliers_before_after.png")

df.to_csv("cleaned_data.csv", index=False)
print("Saved cleaned_data.csv")

# ---------- 4. VISUALIZE INSIGHTS ----------
# Distributions
if len(num_cols):
    df[num_cols].hist(bins=25, figsize=(12, 8), color="steelblue", edgecolor="white")
    plt.suptitle("Distributions of numeric features")
    save("03_distributions.png")

# Correlation heatmap
if len(num_cols) > 1:
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation matrix")
    save("04_correlation.png")

# Top categories for low-cardinality text columns
for c in cat_cols:
    if 2 <= df[c].nunique() <= 30:
        plt.figure(figsize=(8, 5))
        df[c].value_counts().head(10).plot.barh(color="teal")
        plt.title(f"Top categories: {c}")
        plt.gca().invert_yaxis()
        save(f"05_top_{c}.png")
        break  # remove this line to chart every categorical column

print("Charts saved in ./outputs/")
