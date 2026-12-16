"""Protocol tests. Each one fails if training rows and the test split get mixed."""

import json
import unittest
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluation import (
    columns_to_keep,
    column_importance,
    encode_people,
    fit_on_train,
    model_specs,
    rank_models,
    refit_on_columns,
    score_holdout,
    split_features,
    use_reduced_features,
)

ROOT = Path(__file__).resolve().parents[1]


def leak_frame():
    rows = []
    for bmi in [25.0] * 14 + [80.0] * 6:
        rows.append({
            "age": 30,
            "sex": "male",
            "bmi": bmi,
            "children": 0,
            "smoker": "no",
            "region": "northeast",
            "charges": 1000.0 + bmi,
        })
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


class EncodeTests(unittest.TestCase):
    def test_smoker_yes_is_one_and_region_is_not_ranked(self):
        raw = pd.DataFrame([
            {"age": 20, "sex": "male", "bmi": 22.0, "children": 0, "smoker": "yes", "region": "northeast", "charges": 100.0},
            {"age": 20, "sex": "male", "bmi": 22.0, "children": 0, "smoker": "yes", "region": "northeast", "charges": 100.0},
            {"age": 40, "sex": "female", "bmi": 30.0, "children": 2, "smoker": "no", "region": "southwest", "charges": 200.0},
        ])
        out = encode_people(raw)
        self.assertEqual(len(out), 2)
        smoker = out.loc[out["age"] == 20, "smoker"].iloc[0]
        nonsmoker = out.loc[out["age"] == 40, "smoker"].iloc[0]
        self.assertEqual(smoker, 1)
        self.assertEqual(nonsmoker, 0)
        self.assertEqual(out.loc[out["age"] == 20, "sex"].iloc[0], 0)
        self.assertEqual(out.loc[out["age"] == 40, "sex"].iloc[0], 1)
        self.assertNotIn("region", out.columns)
        self.assertEqual(out.loc[out["age"] == 20, "region_northeast"].iloc[0], 1)
        self.assertEqual(out.loc[out["age"] == 40, "region_southwest"].iloc[0], 1)


class CapTests(unittest.TestCase):
    def test_bmi_limits_use_training_rows_only(self):
        encoded = encode_people(leak_frame())
        features = encoded.drop(columns=["charges"])
        target = encoded["charges"]
        oracle_train, oracle_test, _, _ = train_test_split(
            features, target, test_size=0.2, random_state=42
        )
        q1 = oracle_train["bmi"].quantile(0.25)
        q3 = oracle_train["bmi"].quantile(0.75)
        train_upper = q3 + 1.5 * (q3 - q1)
        all_q1 = features["bmi"].quantile(0.25)
        all_q3 = features["bmi"].quantile(0.75)
        all_upper = all_q3 + 1.5 * (all_q3 - all_q1)
        self.assertNotAlmostEqual(train_upper, all_upper)

        x_train, x_test, _, _, lower, upper = split_features(encoded)
        self.assertAlmostEqual(upper, train_upper)
        self.assertAlmostEqual(lower, q1 - 1.5 * (q3 - q1))
        self.assertGreater(oracle_test["bmi"].max(), train_upper)
        self.assertLessEqual(x_test["bmi"].max(), train_upper)
        self.assertLessEqual(x_train["bmi"].max(), train_upper)


class FitTests(unittest.TestCase):
    def test_cv_score_matches_training_rows_only(self):
        x_array, y_array = make_regression(n_samples=30, n_features=2, noise=0.1, random_state=42)
        x_train = pd.DataFrame(x_array, columns=["a", "b"])
        y_train = pd.Series(y_array)
        expected = cross_val_score(LinearRegression(), x_train, y_train, cv=5, scoring="r2").mean()
        _, _, cv_r2, cv_mae = fit_on_train(LinearRegression(), x_train, y_train)
        self.assertAlmostEqual(cv_r2, expected)
        self.assertGreater(cv_mae, 0)

    def test_grid_search_keeps_the_winning_settings(self):
        x_array, y_array = make_regression(n_samples=40, n_features=2, noise=0.1, random_state=42)
        x_train = pd.DataFrame(x_array, columns=["a", "b"])
        y_train = pd.Series(y_array)
        grid = {"n_estimators": [5, 10]}
        estimator = RandomForestRegressor(random_state=42)
        best, _, cv_r2, _ = fit_on_train(estimator, x_train, y_train, grid)
        search = GridSearchCV(RandomForestRegressor(random_state=42), grid, scoring="r2", cv=5)
        search.fit(x_train, y_train)
        self.assertEqual(best.get_params()["n_estimators"], search.best_params_["n_estimators"])
        self.assertAlmostEqual(cv_r2, search.best_score_)
        self.assertEqual(best.get_params()["random_state"], 42)

    def test_svr_scaler_is_fit_on_the_training_rows(self):
        spec = next(item for item in model_specs() if item["name"] == "SVR")
        x_train = pd.DataFrame({
            "a": [float(i) for i in range(20)],
            "b": [i % 2 for i in range(20)],
        })
        y_train = pd.Series([float(i) for i in range(20)])
        best, _, _, _ = fit_on_train(spec["estimator"], x_train, y_train, spec["param_grid"])
        self.assertIsInstance(best, Pipeline)
        self.assertIsInstance(best.named_steps["scale"], StandardScaler)
        self.assertAlmostEqual(best.named_steps["scale"].mean_[0], x_train["a"].mean())


class SelectionTests(unittest.TestCase):
    def test_rank_uses_training_cv_not_the_test_score(self):
        ranked = rank_models([
            {"name": "Weak", "cv_r2": 0.50, "cv_mae": 100.0, "test_r2": 0.99},
            {"name": "Strong", "cv_r2": 0.90, "cv_mae": 400.0, "test_r2": 0.10},
        ])
        self.assertEqual(ranked[0]["name"], "Strong")

    def test_tie_on_cv_r2_prefers_lower_dollar_error(self):
        ranked = rank_models([
            {"name": "Pricey", "cv_r2": 0.80, "cv_mae": 500.0},
            {"name": "Cheaper", "cv_r2": 0.80, "cv_mae": 200.0},
        ])
        self.assertEqual(ranked[0]["name"], "Cheaper")

    def test_reduced_features_stay_when_cv_drop_is_within_one_point(self):
        self.assertTrue(use_reduced_features(0.86, 0.855))
        self.assertFalse(use_reduced_features(0.86, 0.849))

    def test_columns_under_one_percent_are_dropped(self):
        kept = columns_to_keep({
            "smoker": 0.84,
            "bmi": 0.10,
            "age": 0.036,
            "children": 0.011,
            "region": 0.006,
            "sex": 0.003,
        })
        self.assertIn("smoker", kept)
        self.assertNotIn("sex", kept)
        self.assertNotIn("region", kept)

    def test_refit_uses_the_same_settings_on_fewer_columns(self):
        x_array, y_array = make_regression(n_samples=30, n_features=2, noise=0.1, random_state=42)
        x_train = pd.DataFrame(x_array, columns=["a", "b"])
        y_train = pd.Series(y_array)
        fitted = RandomForestRegressor(n_estimators=7, random_state=42).fit(x_train, y_train)
        narrowed = refit_on_columns(fitted, x_train, y_train, ["a"])
        self.assertEqual(narrowed.get_params()["n_estimators"], 7)
        self.assertEqual(list(narrowed.feature_names_in_), ["a"])

    def test_holdout_score_is_r2_mae_and_rmse(self):
        model = LinearRegression().fit([[0], [1], [2]], [0, 2, 4])
        r2, mae, rmse = score_holdout(model, [[3], [5]], [6, 12])
        self.assertAlmostEqual(r2, 1 - 4 / 18)
        self.assertAlmostEqual(mae, 1)
        self.assertAlmostEqual(rmse, 2 ** 0.5)

    def test_importance_ranks_the_real_signal_first(self):
        age = list(range(40))
        x_train = pd.DataFrame({"age": age, "noise": [0.1, -0.2] * 20})
        y_train = pd.Series([3 * value for value in age])
        model = RandomForestRegressor(n_estimators=10, random_state=42).fit(x_train, y_train)
        importance = column_importance(model, x_train, y_train)
        self.assertGreater(importance["age"], importance["noise"])
        linear = LinearRegression().fit(x_train, y_train)
        linear_importance = column_importance(linear, x_train, y_train)
        self.assertGreater(linear_importance["age"], linear_importance["noise"])


class SpecTests(unittest.TestCase):
    def test_specs_cover_the_six_models_and_existing_grids(self):
        specs = {item["name"]: item for item in model_specs()}
        self.assertEqual(
            set(specs),
            {"Linear Regression", "SVR", "Random Forest", "Gradient Boosting", "XGBoost", "AdaBoost"},
        )
        self.assertEqual(
            specs["Random Forest"]["param_grid"]["n_estimators"],
            [10, 40, 50, 98, 100, 120, 150],
        )
        self.assertEqual(
            specs["Gradient Boosting"]["param_grid"]["n_estimators"],
            [10, 15, 19, 20, 21, 50],
        )
        self.assertEqual(
            specs["XGBoost"]["param_grid"]["max_depth"],
            [3, 4, 5],
        )
        self.assertEqual(
            specs["AdaBoost"]["param_grid"],
            {"n_estimators": [50, 100], "learning_rate": [0.1, 1.0]},
        )
        self.assertEqual(specs["Random Forest"]["estimator"].get_params()["random_state"], 42)
        self.assertEqual(specs["XGBoost"]["estimator"].get_params()["random_state"], 42)
        self.assertEqual(specs["AdaBoost"]["estimator"].get_params()["random_state"], 42)
        self.assertIsInstance(specs["SVR"]["estimator"], Pipeline)


class NotebookTests(unittest.TestCase):
    def test_notebook_does_not_score_the_full_dataset(self):
        notebook = json.loads((ROOT / "MLHandsOn.ipynb").read_text(encoding="utf-8"))
        source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        self.assertIn("fit_on_train", source)
        self.assertIn("score_holdout", source)
        self.assertNotIn("cross_val_score", source)
        self.assertNotIn("feature_engine", source)
        self.assertNotIn("random_state=40", source)
        self.assertIn("insurancemodelf.pkl", source)

    def test_correlation_uses_the_training_split(self):
        notebook = json.loads((ROOT / "MLHandsOn.ipynb").read_text(encoding="utf-8"))
        source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        split_at = source.index("split_features(df)")
        self.assertNotIn("df.corr(", source[:split_at])
        self.assertIn("xtrain", source[split_at:])
        self.assertIn(".corr(", source[split_at:])

    def test_saved_notebook_shows_the_test_score(self):
        notebook = json.loads((ROOT / "MLHandsOn.ipynb").read_text(encoding="utf-8"))
        blobs = []
        for cell in notebook["cells"]:
            for output in cell.get("outputs", []):
                blobs.append(json.dumps(output))
        text = "\n".join(blobs)
        self.assertIn("0.901", text)
        self.assertIn("2493.14", text)


if __name__ == "__main__":
    unittest.main()
