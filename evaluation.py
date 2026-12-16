"""Train and compare insurance models without reading the test split."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

SEED = 42


def encode_people(df):
    """Drop duplicate people and turn text columns into numbers."""
    data = df.drop_duplicates().copy()
    data["sex"] = data["sex"].map({"male": 0, "female": 1})
    data["smoker"] = data["smoker"].map({"yes": 1, "no": 0})
    region = pd.get_dummies(data["region"], prefix="region", dtype=int)
    return pd.concat([data.drop(columns=["region"]), region], axis=1)


def split_features(encoded_df, test_size=0.2, seed=SEED):
    """One split. BMI limits come from the training rows, then both sides are clipped."""
    features = encoded_df.drop(columns=["charges"])
    target = encoded_df["charges"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=test_size, random_state=seed
    )
    q1 = x_train["bmi"].quantile(0.25)
    q3 = x_train["bmi"].quantile(0.75)
    iqr = q3 - q1
    lower = float(q1 - 1.5 * iqr)
    upper = float(q3 + 1.5 * iqr)
    x_train = x_train.copy()
    x_test = x_test.copy()
    x_train["bmi"] = x_train["bmi"].clip(lower, upper)
    x_test["bmi"] = x_test["bmi"].clip(lower, upper)
    return x_train, x_test, y_train, y_test, lower, upper


def model_specs():
    """The six models and the grids already used in the notebook, plus AdaBoost."""
    return [
        {"name": "Linear Regression", "estimator": LinearRegression(), "param_grid": None},
        {
            "name": "SVR",
            "estimator": Pipeline([("scale", StandardScaler()), ("model", SVR())]),
            "param_grid": None,
        },
        {
            "name": "Random Forest",
            "estimator": RandomForestRegressor(random_state=SEED),
            "param_grid": {"n_estimators": [10, 40, 50, 98, 100, 120, 150]},
        },
        {
            "name": "Gradient Boosting",
            "estimator": GradientBoostingRegressor(random_state=SEED),
            "param_grid": {
                "n_estimators": [10, 15, 19, 20, 21, 50],
                "learning_rate": [0.1, 0.19, 0.2, 0.21, 0.8, 1],
            },
        },
        {
            "name": "XGBoost",
            "estimator": XGBRegressor(random_state=SEED),
            "param_grid": {
                "n_estimators": [10, 15, 20, 40, 50],
                "max_depth": [3, 4, 5],
                "gamma": [0, 0.15, 0.3, 0.5, 1],
            },
        },
        {
            "name": "AdaBoost",
            "estimator": AdaBoostRegressor(random_state=SEED),
            "param_grid": {"n_estimators": [50, 100], "learning_rate": [0.1, 1.0]},
        },
    ]


def fit_on_train(estimator, x_train, y_train, param_grid=None):
    """Fit and cross-validate on the training split. This function has no test argument."""
    if param_grid:
        search = GridSearchCV(estimator, param_grid, scoring="r2", cv=5)
        search.fit(x_train, y_train)
        best = search.best_estimator_
        cv_r2 = float(search.best_score_)
    else:
        cv_r2 = float(cross_val_score(estimator, x_train, y_train, cv=5, scoring="r2").mean())
        best = clone(estimator).fit(x_train, y_train)
    cv_mae = float(
        -cross_val_score(best, x_train, y_train, cv=5, scoring="neg_mean_absolute_error").mean()
    )
    train_r2 = float(r2_score(y_train, best.predict(x_train)))
    return best, train_r2, cv_r2, cv_mae


def rank_models(rows):
    """Highest training CV R² wins. A test score in the row is ignored."""
    return sorted(rows, key=lambda row: (-row["cv_r2"], row["cv_mae"], row["name"]))


def column_importance(model, x_train, y_train):
    """Tree importance when the model has it. Otherwise permutation importance on train."""
    index = list(x_train.columns) if hasattr(x_train, "columns") else None
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        result = permutation_importance(
            model, x_train, y_train, n_repeats=5, random_state=SEED, scoring="r2"
        )
        values = result.importances_mean
    return pd.Series(values, index=index)


def columns_to_keep(importances, threshold=0.01):
    """Keep columns whose share of positive importance is at least 1%."""
    shares = pd.Series(importances, dtype=float).clip(lower=0)
    total = float(shares.sum())
    if total == 0:
        return list(shares.index)
    shares = shares / total
    return [name for name, share in shares.items() if share >= threshold]


def use_reduced_features(full_cv_r2, reduced_cv_r2, tolerance=0.01):
    """Keep the smaller feature set when training CV R² drops by at most 0.01."""
    return reduced_cv_r2 >= full_cv_r2 - tolerance


def refit_on_columns(estimator, x_train, y_train, columns):
    """Same hyperparameters, fewer columns, training rows only."""
    model = clone(estimator)
    model.fit(x_train[list(columns)], y_train)
    return model


def score_holdout(model, x_test, y_test):
    """One test score: R², MAE in dollars, RMSE in dollars."""
    pred = model.predict(x_test)
    return (
        float(r2_score(y_test, pred)),
        float(mean_absolute_error(y_test, pred)),
        float(np.sqrt(mean_squared_error(y_test, pred))),
    )
