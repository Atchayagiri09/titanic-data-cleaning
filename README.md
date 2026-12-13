# Data Cleaning & Visualization: Titanic Dataset

## Objective
Clean a raw dataset and visualize insights using Python (Pandas, Matplotlib, Seaborn).
**Question explored:** Which factors influenced survival on the Titanic?

## Dataset
Titanic passenger data (891 rows, 12 columns): passenger class, sex, age, fare, family aboard, port of embarkation, and survival.

## Data Cleaning Steps
| Issue | Found | Action |
|---|---|---|
| Missing `Age` | 177 values | Filled with the median |
| Missing `Cabin` | 687 of 891 (77%) | Column dropped (too sparse to be useful) |
| Missing `Embarked` | 2 values | Filled with the most common value (mode) |
| Duplicate rows | 0 | None to remove |
| Outliers in `Age` | 66 values | Capped using the IQR rule (winsorizing) |
| Outliers in `Fare` | 116 values | Capped using the IQR rule (winsorizing) |

Notes on decisions:
- The median was used instead of the mean because age and fare are skewed.
- Outliers were capped rather than deleted, so no rows were lost.
- Count/category columns (`PassengerId`, `Survived`, `Pclass`, `SibSp`, `Parch`) were not capped, since IQR capping is not meaningful for them.

## Key Insights
1. **Sex was the strongest factor.** About 74% of women survived compared with about 19% of men.
2. **Class mattered.** Survival fell from about 63% in 1st class to about 47% in 2nd and about 24% in 3rd.
3. **Sex and class together.** Women in 1st and 2nd class had very high survival rates, while men in 3rd class had the lowest.
4. **Age.** Children had noticeably better survival odds than other age groups, as the age distribution chart shows.
5. **Overall survival rate** was about 38%.

## Visualizations

Charts are saved in the root directory of this repository:

- `01_missing_before.png`: Missing values in the raw data
- `02_outliers_before_after.png`: Boxplots before and after capping
- `03_distributions.png`: Numeric feature distributions
- `04_correlation.png`: Correlation matrix
- `05_top_sex.png`: Survival by sex
- `06_survival_insights.png`: Survival by sex, class, and both combined
- `07_age_vs_survival.png`: Age distribution by survival

### Survival Insights

![Survival insights](06_survival_insights.png)

![Age vs survival](07_age_vs_survival.png)

![Outliers before and after](02_outliers_before_after.png)


## How to Run
```
pip install pandas matplotlib seaborn
python clean_and_visualize.py data.csv
python survival_charts.py
```

## Files
- `clean_and_visualize.py`: cleaning pipeline and general charts
- `survival_charts.py`: survival insight charts
- `data.csv`: raw dataset
- `cleaned_data.csv`: cleaned output
- `outputs/`: generated charts

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn
