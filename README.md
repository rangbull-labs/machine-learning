# Used Car Price Prediction

Predicting used-car resale prices with regression and ensemble models — an end-to-end
supervised machine learning project covering data cleaning, feature engineering, model
selection, and evaluation.

> Portfolio project by **Kapil Limbu** ([rangbull-labs.com](https://rangbull-labs.com)) ·
> Completed as the capstone for the MIT Professional Education *Applied AI & Data Science* program.

---

## Problem

Estimate the resale price of a used car from its attributes (engine power, age, mileage,
transmission, brand, etc.). Framed as a **supervised regression** problem with `Price` as the
target — the kind of model that underpins a consistent, data-driven pricing tool for a used-car
marketplace.

## Dataset

`used_cars.csv` — a public used-car dataset for the Indian market (prices in INR *lakh*),
provided as part of the MIT Applied AI & Data Science program. It contains **7,253 listings**
across **14 columns**. After cleaning and feature engineering, the modeling set is roughly
**6,000 listings** with **53 features** after encoding.

Columns: `S.No.`, `Name`, `Location`, `Year`, `Kilometers_Driven`, `Fuel_Type`, `Transmission`,
`Owner_Type`, `Mileage`, `Engine`, `Power`, `Seats`, `New_price`, and `Price` (the target).
`New_price` is sparsely populated and `Brand` is derived from the high-cardinality `Name` field.

> Educational dataset — not proprietary or production data.

## Approach

- **EDA & cleaning** — dropped rows with a missing target, handled missing values and outliers.
- **Feature engineering** — log-transformed the right-skewed `Price` and `Kilometers_Driven` to
  stabilize variance; extracted `Brand` from the high-cardinality `Name` column to cut
  dimensionality; one-hot encoded categoricals; scaled features for the linear models.
- **Multicollinearity check** — `Engine` and `Power` carry overlapping information about vehicle
  performance; noted and accounted for.
- **Split** — 80 / 20 train/test (4,814 / 1,204 rows).
- **Models** — Linear, Ridge, and Lasso regression; a Decision Tree and a Random Forest, both
  tuned with `GridSearchCV` and 5-fold cross-validation.
- **Metrics** — R², RMSE, MAE, and MAPE (computed on the log-transformed target).

## Results (held-out test set)

| Model              | Test R²    | Test RMSE  | Test MAE   | Test MAPE  |
|--------------------|------------|------------|------------|------------|
| Linear Regression  | 0.9227     | 0.2056     | 0.1533     | 8.86%      |
| Ridge Regression   | 0.9227     | 0.2056     | 0.1533     | 8.86%      |
| Lasso Regression   | 0.9227     | 0.2056     | 0.1533     | 8.86%      |
| Decision Tree      | 0.9047     | 0.2283     | 0.1587     | 8.92%      |
| **Random Forest**  | **0.9417** | **0.1786** | **0.1261** | **7.33%**  |
> Ridge and Lasso converge to essentially the OLS solution here — the linear model isn't overfitting (train R² 0.927 ≈ test R² 0.923), so cross-validated regularization had little to constrain and barely shifted the coefficients (the gap shows only at the fourth decimal, e.g. test MAPE 8.857 / 8.856 / 8.858). The meaningful improvement comes from the tree-based models, which capture non-linear structure the linear models can't.

**Random Forest** was selected as the best model — highest test R² and lowest error across the
board, while generalizing well (training R² 0.99 vs. test 0.94 indicates only mild overfitting,
controlled via cross-validated `max_depth` / `min_samples_split` tuning).

*RMSE and MAE are reported on the log scale; R² and MAPE are scale-interpretable.*

## Key insights

- **Vehicle power** and **engine size** are the dominant price drivers (≈0.22 and ≈0.20
  feature importance), followed by **year** (age) and whether the car has a **manual
  transmission**.
- Higher **kilometers driven** lowers resale value, as expected.
- Tree-based / ensemble models clearly outperform linear models, confirming that resale
  price depends on **non-linear** relationships among features.

## How to run

```bash
git clone https://github.com/rangbull-labs/machine-learning.git
cd machine-learning
pip install -r requirements.txt
jupyter notebook   # open the .ipynb and run all cells
```

Place `used_cars.csv` where the notebook expects it (see the data-loading cell near the top), or
update the path.

## Future work

- Gradient Boosting / XGBoost for a likely accuracy lift over Random Forest.
- Derive `car_age` from `Year` and revisit feature engineering.
- Broader hyperparameter search and additional ensembling.

## Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter

---

*Educational portfolio project — built to demonstrate core ML workflow and model-selection
discipline.*
