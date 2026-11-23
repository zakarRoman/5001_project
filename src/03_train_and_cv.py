"""
Step 3: Shared 5-Fold Cross-Validation, Controlled Tuning, and Validation Interpretability
DSC5001 Project - Team MindScope
Strictly uses ONLY the 80% training set; locked 20% test set is untouched.
"""
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

RAW_PATH = os.path.join("data", "raw", "Student Social Media And Mental Health Impact.csv")
SPLIT_PATH = os.path.join("results", "splits", "split_indices.csv")
CV_DIR = os.path.join("results", "cv")
os.makedirs(CV_DIR, exist_ok=True)

TARGET = "Mental_Health_Score"

DEMO_COLS = ["Age", "Gender", "Country", "Academic_Level"]
SM_COLS = ["Avg_Daily_Usage_Hours", "Daily_Unlocks", "Most_Used_Platform", "Purpose_Of_Use"]
LIFE_COLS = ["Study_Hours", "Physical_Activity_Hours", "Sleep_Hours_Per_Night"]
STRESS_COLS = ["Stress_Level"]

FEATURE_GROUPS = {
    "D": DEMO_COLS,
    "D+S": DEMO_COLS + SM_COLS,
    "D+L": DEMO_COLS + LIFE_COLS,
    "S+L": SM_COLS + LIFE_COLS,
    "D+S+L": DEMO_COLS + SM_COLS + LIFE_COLS,
    "D+S+L+Stress": DEMO_COLS + SM_COLS + LIFE_COLS + STRESS_COLS,
}

NUMERIC_ALL = {
    "Age", "Avg_Daily_Usage_Hours", "Daily_Unlocks",
    "Study_Hours", "Physical_Activity_Hours", "Sleep_Hours_Per_Night"
}


def build_pipeline(cols: list[str], model_name: str) -> Pipeline:
    num_cols = [c for c in cols if c in NUMERIC_ALL]
    cat_cols = [c for c in cols if c not in NUMERIC_ALL]

    transformers = []
    if num_cols:
        if model_name == "Ridge":
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
        else:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ])
        transformers.append(("num", num_pipe, num_cols))

    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(
                min_frequency=20,
                handle_unknown="infrequent_if_exist",
                sparse_output=False,
            )),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

    prep = ColumnTransformer(transformers=transformers, remainder="drop")

    if model_name == "Mean_Baseline":
        est = DummyRegressor(strategy="mean")
    elif model_name == "Ridge":
        est = Ridge()
    elif model_name == "Random_Forest":
        est = RandomForestRegressor(random_state=42, n_jobs=-1)
    elif model_name == "Gradient_Boosting":
        est = GradientBoostingRegressor(random_state=42)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline([("prep", prep), ("model", est)])


PARAM_GRIDS = {
    "Mean_Baseline": [{}],
    "Ridge": [{"model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 500.0]}],
    "Random_Forest": [{
        "model__n_estimators": [200],
        "model__max_depth": [6, 10, 16, None],
        "model__min_samples_leaf": [2, 5, 10],
        "model__max_features": ["sqrt", 0.6],
    }],
    "Gradient_Boosting": [{
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [2, 3, 4],
        "model__subsample": [0.8],
    }],
}


def main():
    t0 = time.time()
    df = pd.read_csv(RAW_PATH).drop_duplicates().reset_index(drop=True)
    # Primary cleaning rule: flag negative Physical_Activity_Hours as missing (NaN)
    df.loc[df["Physical_Activity_Hours"] < 0, "Physical_Activity_Hours"] = np.nan

    splits = pd.read_csv(SPLIT_PATH)
    train_mask = splits["split"] == "train"
    df_train = df.loc[train_mask].reset_index(drop=True)
    folds = splits.loc[train_mask, "cv_fold"].values
    y_train = df_train[TARGET].values

    # Build explicit list of (train_idx, val_idx) for the shared 5 folds
    cv_splits = []
    for k in range(5):
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        cv_splits.append((tr_idx, va_idx))

    cv_summary_rows = []
    cv_fold_rows = []
    selected_params = {}
    oof_preds = pd.DataFrame({
        "row_id_dedup": splits.loc[train_mask, "row_id_dedup"].values,
        "cv_fold": folds,
        "y_true": y_train,
    })

    models_order = ["Mean_Baseline", "Ridge", "Random_Forest", "Gradient_Boosting"]

    for fg_name, cols in FEATURE_GROUPS.items():
        X_fg = df_train[cols]
        selected_params[fg_name] = {}
        for m_name in models_order:
            t_start = time.time()
            # Mean_Baseline is invariant to features; still run cleanly for completeness
            pipe = build_pipeline(cols, m_name)
            gs = GridSearchCV(
                estimator=pipe,
                param_grid=PARAM_GRIDS[m_name],
                scoring="neg_root_mean_squared_error",
                cv=cv_splits,
                n_jobs=-1,
                refit=False,
            )
            gs.fit(X_fg, y_train)
            best_p = gs.best_params_
            selected_params[fg_name][m_name] = best_p

            # Refit on each fold with best_params to collect exact fold metrics & OOF predictions
            oof = np.zeros(len(df_train), dtype=float)
            fold_rmses, fold_maes, fold_r2s = [], [], []
            for k, (tr_idx, va_idx) in enumerate(cv_splits):
                fold_pipe = build_pipeline(cols, m_name)
                fold_pipe.set_params(**best_p)
                fold_pipe.fit(X_fg.iloc[tr_idx], y_train[tr_idx])
                pred_va = fold_pipe.predict(X_fg.iloc[va_idx])
                oof[va_idx] = pred_va

                rmse_k = root_mean_squared_error(y_train[va_idx], pred_va)
                mae_k = mean_absolute_error(y_train[va_idx], pred_va)
                r2_k = r2_score(y_train[va_idx], pred_va)
                fold_rmses.append(rmse_k)
                fold_maes.append(mae_k)
                fold_r2s.append(r2_k)
                cv_fold_rows.append({
                    "feature_group": fg_name,
                    "model": m_name,
                    "fold": k,
                    "rmse": rmse_k,
                    "mae": mae_k,
                    "r2": r2_k,
                })

            oof_col = f"{fg_name}__{m_name}"
            oof_preds[oof_col] = oof
            elapsed = time.time() - t_start

            row = {
                "feature_group": fg_name,
                "model": m_name,
                "cv_rmse_mean": float(np.mean(fold_rmses)),
                "cv_rmse_sd": float(np.std(fold_rmses, ddof=1)),
                "cv_mae_mean": float(np.mean(fold_maes)),
                "cv_mae_sd": float(np.std(fold_maes, ddof=1)),
                "cv_r2_mean": float(np.mean(fold_r2s)),
                "cv_r2_sd": float(np.std(fold_r2s, ddof=1)),
                "oof_rmse": float(root_mean_squared_error(y_train, oof)),
                "best_params": json.dumps(best_p),
                "fit_seconds": round(elapsed, 2),
            }
            cv_summary_rows.append(row)
            print(
                f"[{fg_name:12s} | {m_name:17s}] "
                f"RMSE={row['cv_rmse_mean']:.4f}±{row['cv_rmse_sd']:.4f} | "
                f"MAE={row['cv_mae_mean']:.4f} | R2={row['cv_r2_mean']:.4f} "
                f"({elapsed:.1f}s) params={best_p}"
            )

    cv_summary_df = pd.DataFrame(cv_summary_rows)
    cv_summary_df.to_csv(os.path.join(CV_DIR, "cv_summary.csv"), index=False)
    pd.DataFrame(cv_fold_rows).to_csv(os.path.join(CV_DIR, "cv_fold_details.csv"), index=False)
    oof_preds.to_csv(os.path.join(CV_DIR, "oof_predictions.csv"), index=False)
    with open(os.path.join(CV_DIR, "selected_hyperparams.json"), "w") as f:
        json.dump(selected_params, f, indent=2)

    # --- Validation Permutation Importance (on D+S+L and D+S+L+Stress) ---
    print("\nComputing out-of-fold validation permutation importance...")
    perm_rows = []
    for fg_name in ["D+S+L", "D+S+L+Stress"]:
        cols = FEATURE_GROUPS[fg_name]
        X_fg = df_train[cols]
        for m_name in ["Ridge", "Random_Forest", "Gradient_Boosting"]:
            best_p = selected_params[fg_name][m_name]
            fold_imp = []
            for k, (tr_idx, va_idx) in enumerate(cv_splits):
                fold_pipe = build_pipeline(cols, m_name)
                fold_pipe.set_params(**best_p)
                fold_pipe.fit(X_fg.iloc[tr_idx], y_train[tr_idx])
                pi = permutation_importance(
                    fold_pipe,
                    X_fg.iloc[va_idx],
                    y_train[va_idx],
                    scoring="neg_root_mean_squared_error",
                    n_repeats=10,
                    random_state=42 + k,
                    n_jobs=-1,
                )
                # Note: higher importance = larger increase in RMSE when permuted
                fold_imp.append(pi.importances_mean)
            fold_imp = np.array(fold_imp)  # (5, n_features)
            for j, col in enumerate(cols):
                perm_rows.append({
                    "feature_group": fg_name,
                    "model": m_name,
                    "feature": col,
                    "delta_rmse_mean": float(np.mean(fold_imp[:, j])),
                    "delta_rmse_sd": float(np.std(fold_imp[:, j], ddof=1)),
                })
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(os.path.join(CV_DIR, "val_permutation_importance.csv"), index=False)

    # --- Standardized Ridge Coefficients across CV folds (D+S+L and D+S+L+Stress) ---
    print("Computing standardized Ridge coefficients across CV folds...")
    coef_rows = []
    for fg_name in ["D+S+L", "D+S+L+Stress"]:
        cols = FEATURE_GROUPS[fg_name]
        X_fg = df_train[cols]
        best_p = selected_params[fg_name]["Ridge"]
        # Fit on full training set to get canonical feature names + also across 5 folds for stability
        full_pipe = build_pipeline(cols, "Ridge")
        full_pipe.set_params(**best_p)
        full_pipe.fit(X_fg, y_train)
        feat_names = full_pipe.named_steps["prep"].get_feature_names_out()
        full_coefs = full_pipe.named_steps["model"].coef_

        # Map fold coefs by feature name (infrequent categories may vary slightly by fold)
        fold_coef_map = {fn: [] for fn in feat_names}
        for k, (tr_idx, _) in enumerate(cv_splits):
            fp = build_pipeline(cols, "Ridge")
            fp.set_params(**best_p)
            fp.fit(X_fg.iloc[tr_idx], y_train[tr_idx])
            fn_k = fp.named_steps["prep"].get_feature_names_out()
            co_k = fp.named_steps["model"].coef_
            for fn, c in zip(fn_k, co_k):
                if fn in fold_coef_map:
                    fold_coef_map[fn].append(float(c))

        for fn, fc in zip(feat_names, full_coefs):
            vals = fold_coef_map[fn]
            coef_rows.append({
                "feature_group": fg_name,
                "feature": fn,
                "coef_full_train": float(fc),
                "coef_cv_mean": float(np.mean(vals)) if vals else float(fc),
                "coef_cv_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            })
    coef_df = pd.DataFrame(coef_rows)
    coef_df.to_csv(os.path.join(CV_DIR, "ridge_standardized_coefs.csv"), index=False)

    print(f"\nCompleted Step 3 in {time.time() - t0:.1f}s. Saved all CV artifacts to {CV_DIR}.")


if __name__ == "__main__":
    main()
