"""Survival insight charts. Run AFTER clean_and_visualize.py:  py survival_charts.py"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")
Path("outputs").mkdir(exist_ok=True)
df = pd.read_csv("cleaned_data.csv")

print("Overall survival rate: %.1f%%" % (df["survived"].mean() * 100))
print("\nSurvival rate by sex (%):\n", (df.groupby("sex")["survived"].mean() * 100).round(1))
print("\nSurvival rate by class (%):\n", (df.groupby("pclass")["survived"].mean() * 100).round(1))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
sns.barplot(data=df, x="sex", y="survived", ax=axes[0], palette="Set2", errorbar=None)
axes[0].set_title("Survival rate by sex")
sns.barplot(data=df, x="pclass", y="survived", ax=axes[1], palette="Set2", errorbar=None)
axes[1].set_title("Survival rate by passenger class")
sns.barplot(data=df, x="pclass", y="survived", hue="sex", ax=axes[2], errorbar=None)
axes[2].set_title("Survival rate by class and sex")
for ax in axes:
    ax.set_ylabel("Survival rate")
plt.tight_layout()
plt.savefig("outputs/06_survival_insights.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", hue="survived", bins=20, multiple="stack")
plt.title("Age distribution by survival (0 = died, 1 = survived)")
plt.tight_layout()
plt.savefig("outputs/07_age_vs_survival.png", dpi=150)
plt.close()
print("\nSaved outputs/06_survival_insights.png and outputs/07_age_vs_survival.png")
