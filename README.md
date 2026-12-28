# Housing Price Prediction — Multiple Linear Regression (RFE & Backward Elimination)

## Project Overview
This project builds a supervised **Multiple Linear Regression** model to predict residential property prices (`price`) from physical, architectural, and amenity features. To eliminate uninformative predictors, prevent multicollinearity, and achieve a parsimonious model, the pipeline combines **Recursive Feature Elimination (RFE)** with **Backward Elimination** ($p$-value pruning and VIF diagnostics) using `scikit-learn` and `statsmodels`.

## Objectives
* Perform Exploratory Data Analysis (EDA) across numerical and categorical housing attributes.
* Preprocess binary (`yes`/`no`) and multi-class (`furnishingstatus`) categorical features without introducing the dummy variable trap.
* Prevent data leakage by splitting train/test data **before** fitting `MinMaxScaler`.
* Select an optimal, statistically significant feature subset using RFE and Backward Elimination ($p < 0.05$, $\text{VIF} < 5$).
* Validate OLS assumptions via residual distribution and residuals-vs-fitted diagnostics.
* Evaluate generalization on unseen test data ($R^2$, Adjusted $R^2$, MAE, MSE, RMSE) and provide a reusable price-calculator utility function.

## Dataset Description
The dataset (`dataset/original_dataset.csv`) contains **545 rows** and **13 columns** with **0 missing values**:
* **Target Variable:** `price` (continuous numeric)
* **Numerical Features:** `area`, `bedrooms`, `bathrooms`, `stories`, `parking`
* **Binary Categorical Features (`yes`/`no`):** `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`
* **Multi-Class Categorical Feature:** `furnishingstatus` (`furnished`, `semi-furnished`, `unfurnished`)

## Methodology
1. **Encoding:** Mapped binary `yes`/`no` columns to `1`/`0` and one-hot encoded `furnishingstatus` with `drop_first=True`.
2. **Train-Test Split & Scaling:** Split 70% train ($n = 381$) / 30% test ($n = 164$) with `random_state=100`, then fitted `MinMaxScaler` strictly on `X_train` numerical columns and transformed `X_test`.
3. **RFE:** Used `sklearn.feature_selection.RFE` with `LinearRegression` to select the top 10 features (eliminating `semi-furnished`, `basement`, and `unfurnished`).
4. **Backward Elimination & VIF:** Fitted `statsmodels.OLS` (`lm1`), dropped `bedrooms` ($p = 0.074 > 0.05$), and refitted the final 9-feature OLS model (`lm2`).
5. **Diagnostics & Evaluation:** Checked residual normality and homoscedasticity, then evaluated `lm2` on the test set.

## Repository Structure
```text
01-multiple-linear-regression/
├── dataset/
│   └── original_dataset.csv
├── multiple_linear_regression.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation & Usage
1. Clone the repository and navigate to the project folder:
   ```bash
   cd 01-multiple-linear-regression
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch Jupyter and open `multiple_linear_regression.ipynb`:
   ```bash
   jupyter notebook multiple_linear_regression.ipynb
   ```

## Actual Results
* **Final Selected Features (9):** `area`, `bathrooms`, `stories`, `mainroad`, `guestroom`, `hotwaterheating`, `airconditioning`, `parking`, `prefarea` (all $p \le 0.003$, max $\text{VIF} = 1.36$).
* **Training Set ($n = 381$):** $R^2 = 0.666$, Adjusted $R^2 = 0.658$, $F$-statistic $= 82.37$ ($p = 6.67 \times 10^{-83}$).
* **Test Set ($n = 164$):**
  * $R^2 = 0.6482$
  * Adjusted $R^2 = 0.6276$
  * MAE $= 870,180.45$
  * MSE $= 1,381,272,783,823.26$
  * RMSE $= 1,175,275.62$
* **Top Feature Impacts:** `area` (25.15%), `bathrooms` (22.00%), `stories` (11.64%), `hotwaterheating` (9.79%), `airconditioning` (7.55%).

## Conclusion
Combining RFE with OLS Backward Elimination reduced 13 encoded predictors down to 9 statistically significant, low-collinearity features while preserving predictive performance ($R^2 = 0.6482$ on the test set). Structural size and layout (`area`, `bathrooms`, `stories`) drive nearly 59% of the model's total feature impact, complemented by climate/utility amenities (`hotwaterheating`, `airconditioning`) and location/parking factors.
