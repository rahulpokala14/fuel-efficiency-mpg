# Vehicle Fuel-Efficiency (MPG) Prediction

Predicting a car's fuel efficiency (miles per gallon) from its engine and body specifications, and finding which specifications matter most.

## Problem
Fuel efficiency depends on several related vehicle properties (weight, engine size, power, age). I wanted to build a model that predicts mpg from these specs and to understand which ones drive it.

## Data
- **Auto MPG dataset**, 398 cars, model years 1970-1982 (original source: UCI Machine Learning Repository; this project downloads a copy from the `mwaskom/seaborn-data` GitHub repository).
- **Inputs:** cylinders, displacement, horsepower, weight, acceleration, model year, origin (USA / Japan / Europe).
- **Target:** `mpg`.
- 6 rows have missing horsepower; these are filled with the median inside the model pipeline (so the test set never leaks into the fill value).

## Method
1. Split the data 80% train / 20% test (fixed random seed).
2. Preprocessing in a scikit-learn `Pipeline`: median imputation, standard scaling for numeric columns, one-hot encoding for origin.
3. Compared three models: Ridge regression (linear baseline), Random Forest, Gradient Boosting.
4. Evaluated with 5-fold cross-validation on the training set, then once on the held-out test set (R2, MAE, RMSE).
5. Used permutation importance on the original columns to see which inputs matter most.

## Results
| Model | CV R2 | Test R2 | Test MAE (mpg) | Test RMSE (mpg) |
|---|---|---|---|---|
| Ridge (linear) | 0.804 | 0.845 | 2.29 | 2.89 |
| Random Forest | 0.854 | **0.913** | **1.59** | **2.17** |
| Gradient Boosting | 0.875 | 0.896 | 1.77 | 2.36 |

Permutation importance (drop in R2): model year 0.291, displacement 0.141, weight 0.136, horsepower 0.054, cylinders 0.023, acceleration 0.012, origin 0.007.

Charts are saved in `results_p1/` after running: `parity.png` (actual vs predicted) and `importance.png`.

## Key findings
- Tree-based models beat the linear baseline, which suggests the relationship is not purely linear.
- Model year ranks highest, consistent with fuel-economy improvements over the period.
- Weight, displacement and cylinders are strongly related to each other, so their importance is shared between them. The individual numbers should not be over-interpreted.

## How to run
```bash
pip install -r requirements.txt
python p1_fuel_efficiency_mpg.py
```
Needs an internet connection (the data downloads automatically). Run time is under a minute.

## Limitations
- Small dataset (398 cars) from 1970-1982, so the model does not apply to modern vehicles.
- Single train/test split; the test score would vary with a different split.
- No hyperparameter tuning was done.

## Possible extensions
Tune the models with cross-validated search, try log-transforming mpg, or add a small web form to predict mpg for a custom car.

## Tools
Python, pandas, scikit-learn, matplotlib.

## Author
Rahul Pokala, B.E. Mechanical Engineering, BITS Pilani Hyderabad Campus
