"""Train and evaluate Linear Regression and Random Forest for each vehicle table.

Run ``python modeling.py`` to print the evaluation tables in the terminal.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data_utils import CATEGORIES, Category, load_clean, to_long, usable_features

MODEL_NAMES = ("Linear Regression", "Random Forest")
SEED = 42


@dataclass
class CategoryResult:
    cat: Category
    wide: pd.DataFrame           # one row per vehicle (cleaned)
    long: pd.DataFrame           # one row per vehicle x driving condition
    cat_cols: list
    num_cols: list
    models: dict                 # name -> fitted sklearn pipeline (trained on 80 % split)
    test: pd.DataFrame           # test rows with actual + predictions
    metrics: pd.DataFrame        # hold-out test metrics per model
    cv: pd.DataFrame             # 5-fold grouped cross-validation per model
    train_ids: set
    test_ids: set
    importance: pd.DataFrame     # Random Forest feature importance (grouped by feature)

    @property
    def features(self) -> list:
        return self.cat_cols + self.num_cols


def build_pipeline(name: str, cat_cols: list, num_cols: list) -> Pipeline:
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols), ("num", "passthrough", num_cols)]
    )
    if name == "Linear Regression":
        est = LinearRegression()
    else:
        est = RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1)
    return Pipeline([("pre", pre), ("model", est)])


def score(cat: Category, y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    mae_native = mean_absolute_error(cat.to_native(y_true), cat.to_native(y_pred))
    return {"MAE": mae, "RMSE": rmse, "R2": r2, f"MAE ({cat.native_unit})": mae_native}


def _grouped_importance(pipe: Pipeline, cat_cols: list, num_cols: list) -> pd.DataFrame:
    names = pipe.named_steps["pre"].get_feature_names_out()
    imp = pipe.named_steps["model"].feature_importances_
    grouped = {c: 0.0 for c in cat_cols + num_cols}
    for n, v in zip(names, imp):
        for c in cat_cols:
            if n.startswith(f"cat__{c}_"):
                grouped[c] += v
                break
        else:
            grouped[n.replace("num__", "")] += v
    out = pd.DataFrame({"Feature": list(grouped), "Importance": list(grouped.values())})
    return out.sort_values("Importance", ascending=False).reset_index(drop=True)


def train_category(cat: Category, data_dir: Path | str) -> CategoryResult:
    wide = load_clean(data_dir, cat)
    long = to_long(wide, cat)
    cat_cols, num_cols = usable_features(long, cat)
    feats = cat_cols + num_cols

    X, y, groups = long[feats], long["target"].to_numpy(), long["vehicle_id"].to_numpy()

    # 80 / 20 split by vehicle: the City and Highway rows of one vehicle never
    # end up on different sides of the split.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(splitter.split(X, y, groups=groups))

    test = long.iloc[te][["vehicle_id", "Condition", "native", "target"]].copy()
    models, metric_rows, cv_rows = {}, [], []
    importance = pd.DataFrame()

    for name in MODEL_NAMES:
        pipe = build_pipeline(name, cat_cols, num_cols)
        pipe.fit(X.iloc[tr], y[tr])
        pred = pipe.predict(X.iloc[te])
        models[name] = pipe
        test[f"pred {name}"] = pred
        metric_rows.append({"Model": name, **score(cat, y[te], pred)})

        cvr = cross_validate(
            build_pipeline(name, cat_cols, num_cols), X, y, groups=groups,
            cv=GroupKFold(n_splits=5),
            scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"},
        )
        cv_rows.append({
            "Model": name,
            "CV MAE": -cvr["test_mae"].mean(),
            "CV RMSE": -cvr["test_rmse"].mean(),
            "CV R2 (mean)": cvr["test_r2"].mean(),
            "CV R2 (std)": cvr["test_r2"].std(),
        })
        if name == "Random Forest":
            importance = _grouped_importance(pipe, cat_cols, num_cols)

    return CategoryResult(
        cat=cat, wide=wide, long=long, cat_cols=cat_cols, num_cols=num_cols, models=models,
        test=test, metrics=pd.DataFrame(metric_rows), cv=pd.DataFrame(cv_rows),
        train_ids=set(long.iloc[tr]["vehicle_id"]), test_ids=set(long.iloc[te]["vehicle_id"]),
        importance=importance,
    )


def train_all(data_dir: Path | str) -> dict[str, CategoryResult]:
    return {key: train_category(cat, data_dir) for key, cat in CATEGORIES.items()}


def predict_native(cr: CategoryResult, model_name: str, vehicle_id: int) -> dict[str, float]:
    """Predicted City / Highway consumption of one vehicle in the dataset unit."""
    rows = cr.long[cr.long["vehicle_id"] == vehicle_id]
    pred = cr.models[model_name].predict(rows[cr.features])
    return dict(zip(rows["Condition"], cr.cat.to_native(pred)))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    results = train_all(Path(__file__).parent / "data")
    for key, cr in results.items():
        print(f"\n=== {cr.cat.label}: {len(cr.wide)} vehicles, {len(cr.long)} rows "
              f"(target in {cr.cat.target_unit}) ===")
        print("Features:", cr.features)
        print("\nHold-out test (80/20 split by vehicle):")
        print(cr.metrics.round(4).to_string(index=False))
        print("\n5-fold grouped cross-validation:")
        print(cr.cv.round(4).to_string(index=False))
        print("\nRandom Forest feature importance:")
        print(cr.importance.round(3).to_string(index=False))
