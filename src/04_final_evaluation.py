"""
Step 4: Frozen Locked-Test-Set Evaluation (Run Once), Paired Bootstrap CIs,
        Subgroup Error Analysis, Residual Diagnostics, and Sensitivity Analyses.
DSC5001 Project - Team MindScope
"""
import json
import os
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

# Import shared definitions from Step 3
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
step3 = import_module("03_train_and_cv")
build_pipeline = step3.build_pipeline
FEATURE_GROUPS = step3.FEATURE_GROUPS
TARGET = step3.TARGET

warnings.filterwarnings("ignore", category=UserWarning)

RAW_PATH = os.path.join("data", "raw", "Student Social Media And Mental Health Impact.csv")
SPLIT_PATH = os.path.join("results", "splits", "split_indices.csv")
PARAMS_PATH = os.path.join("results", "cv", "selected_hyperparams.json")
EVAL_DIR = os.path.join("results", "evaluation")
MODEL_DIR = os.path.join("models")
for d in [EVAL_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)


def paired_bootstrap_rmse_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """
    Compute paired bootstrap distribution for RMSE(A) - RMSE(B).
    Negative difference means Model A has lower (better) RMSE than Model B.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    sq_a = (y_true - pred_a) ** 2
    sq_b = (y_true - pred_b) ** 2
    obs_rmse_a = float(np.sqrt(np.mean(sq_a)))
    obs_rmse_b = float(np.sqrt(np.mean(sq_b)))
    obs_diff = obs_rmse_a - obs_rmse_b

    idx = rng.integers(0, n, size=(n_boot, n))
    boot_rmse_a = np.sqrt(np.mean(sq_a[idx], axis=1))
    boot_rmse_b = np.sqrt(np.mean(sq_b[idx], axis=1))
    diffs = boot_rmse_a - boot_rmse_b

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_a_better = float(np.mean(diffs < 0))
    return {
        "rmse_a": obs_rmse_a,
        "rmse_b": obs_rmse_b,
        "diff_a_minus_b": obs_diff,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "boot_sd": float(np.std(diffs, ddof=1)),
        "prob_a_better": p_a_better,
        "excludes_zero": bool(ci_high < 0 or ci_low > 0),
    }


def main():
    df_raw_dedup = pd.read_csv(RAW_PATH).drop_duplicates().reset_index(drop=True)
    splits = pd.read_csv(SPLIT_PATH)
    with open(PARAMS_PATH) as f:
        selected_params = json.load(f)

    # Primary cleaned dataset (negative PA flagged as NaN)
    df = df_raw_dedup.copy()
    df.loc[df["Physical_Activity_Hours"] < 0, "Physical_Activity_Hours"] = np.nan

    train_mask = splits["split"] == "train"
    test_mask = splits["split"] == "test"

    df_train = df.loc[train_mask].reset_index(drop=True)
    df_test = df.loc[test_mask].reset_index(drop=True)
    y_train = df_train[TARGET].values
    y_test = df_test[TARGET].values

    models_order = ["Mean_Baseline", "Ridge", "Random_Forest", "Gradient_Boosting"]

    test_rows = []
    test_preds = pd.DataFrame({
        "row_id_dedup": splits.loc[test_mask, "row_id_dedup"].values,
        "Gender": df_test["Gender"].values,
        "Academic_Level": df_test["Academic_Level"].values,
        "Stress_Level": df_test["Stress_Level"].values,
        "y_true": y_test,
    })

    print("=== LOCKED TEST SET EVALUATION (n = 1,000, RUN ONCE) ===")
    for fg_name, cols in FEATURE_GROUPS.items():
        X_tr = df_train[cols]
        X_te = df_test[cols]
        for m_name in models_order:
            best_p = selected_params[fg_name][m_name]
            pipe = build_pipeline(cols, m_name)
            pipe.set_params(**best_p)
            pipe.fit(X_tr, y_train)

            # Save key fitted models to models/
            if fg_name in ["D", "D+S", "D+L", "D+S+L", "D+S+L+Stress"] and m_name != "Mean_Baseline":
                safe_fg = fg_name.replace("+", "_")
                model_path = os.path.join(MODEL_DIR, f"{safe_fg}__{m_name}.joblib")
                joblib.dump(pipe, model_path)
            elif fg_name == "D+S+L" and m_name == "Mean_Baseline":
                joblib.dump(pipe, os.path.join(MODEL_DIR, "Mean_Baseline.joblib"))

            pred = pipe.predict(X_te)
            col_key = f"{fg_name}__{m_name}"
            test_preds[col_key] = pred

            rmse = float(root_mean_squared_error(y_test, pred))
            mae = float(mean_absolute_error(y_test, pred))
            r2 = float(r2_score(y_test, pred))
            test_rows.append({
                "feature_group": fg_name,
                "model": m_name,
                "test_rmse": rmse,
                "test_mae": mae,
                "test_r2": r2,
                "best_params": json.dumps(best_p),
            })
            print(f"  [{fg_name:12s} | {m_name:17s}] Test RMSE={rmse:.4f} | MAE={mae:.4f} | R2={r2:.4f}")

    test_summary_df = pd.DataFrame(test_rows)
    test_summary_df.to_csv(os.path.join(EVAL_DIR, "test_summary.csv"), index=False)
    test_preds.to_csv(os.path.join(EVAL_DIR, "test_predictions.csv"), index=False)

    # --- Paired Bootstrap 95% CIs for Test RMSE Differences ---
    print("\n=== PAIRED BOOTSTRAP 95% CIs FOR TEST RMSE DIFFERENCES (B = 2,000) ===")
    comparisons = [
        ("RQ1: RF (D+S+L) vs RF (D+L) [Add S to D+L]", "D+S+L__Random_Forest", "D+L__Random_Forest"),
        ("RQ1: Ridge (D+S+L) vs Ridge (D+L) [Add S to D+L]", "D+S+L__Ridge", "D+L__Ridge"),
        ("RQ1: RF (D+S) vs RF (D) [Add S to D]", "D+S__Random_Forest", "D__Random_Forest"),
        ("RQ1: RF (D+L) vs RF (D) [Add L to D]", "D+L__Random_Forest", "D__Random_Forest"),
        ("RQ1: RF (D+S+L) vs RF (D+S) [Add L to D+S]", "D+S+L__Random_Forest", "D+S__Random_Forest"),
        ("RQ1: RF (D+S+L) vs RF (S+L) [Add D to S+L]", "D+S+L__Random_Forest", "S+L__Random_Forest"),
        ("RQ2: RF vs Ridge on D+S+L", "D+S+L__Random_Forest", "D+S+L__Ridge"),
        ("RQ2: GB vs Ridge on D+S+L", "D+S+L__Gradient_Boosting", "D+S+L__Ridge"),
        ("RQ2: RF vs GB on D+S+L", "D+S+L__Random_Forest", "D+S+L__Gradient_Boosting"),
        ("Baseline: RF (D+S+L) vs Mean Baseline", "D+S+L__Random_Forest", "D+S+L__Mean_Baseline"),
        ("Baseline: Ridge (D+S+L) vs Mean Baseline", "D+S+L__Ridge", "D+S+L__Mean_Baseline"),
        ("RQ3: RF (D+S+L+Stress) vs RF (D+S+L)", "D+S+L+Stress__Random_Forest", "D+S+L__Random_Forest"),
        ("RQ3: GB (D+S+L+Stress) vs GB (D+S+L)", "D+S+L+Stress__Gradient_Boosting", "D+S+L__Gradient_Boosting"),
        ("RQ3: Ridge (D+S+L+Stress) vs Ridge (D+S+L)", "D+S+L+Stress__Ridge", "D+S+L__Ridge"),
    ]
    boot_rows = []
    for label, col_a, col_b in comparisons:
        res = paired_bootstrap_rmse_diff(y_test, test_preds[col_a].values, test_preds[col_b].values, n_boot=2000, seed=42)
        res["comparison"] = label
        res["model_a"] = col_a
        res["model_b"] = col_b
        boot_rows.append(res)
        sig = "*" if res["excludes_zero"] else "ns"
        print(
            f"  {label:48s}: diff={res['diff_a_minus_b']:+.4f} "
            f"[{res['ci_95_low']:+.4f}, {res['ci_95_high']:+.4f}] ({sig})"
        )
    pd.DataFrame(boot_rows).to_csv(os.path.join(EVAL_DIR, "paired_bootstrap_ci.csv"), index=False)

    # --- Subgroup Error Analysis by Academic_Level, Gender, and Stress_Level ---
    print("\n=== SUBGROUP ERROR ANALYSIS ON TEST SET ===")
    subgroup_rows = []
    for key_label, pred_col in [
        ("RF (D+S+L)", "D+S+L__Random_Forest"),
        ("RF (D+S+L+Stress)", "D+S+L+Stress__Random_Forest"),
        ("Ridge (D+S+L)", "D+S+L__Ridge"),
        ("Ridge (D+S+L+Stress)", "D+S+L+Stress__Ridge"),
    ]:
        for grp_col in ["Academic_Level", "Gender", "Stress_Level"]:
            for val, sub in test_preds.groupby(grp_col):
                err = sub[pred_col].values - sub["y_true"].values
                subgroup_rows.append({
                    "model_label": key_label,
                    "subgroup_var": grp_col,
                    "subgroup_val": val,
                    "n": int(len(sub)),
                    "rmse": float(np.sqrt(np.mean(err ** 2))),
                    "mae": float(np.mean(np.abs(err))),
                    "mean_bias_pred_minus_true": float(np.mean(err)),
                    "r2": float(r2_score(sub["y_true"].values, sub[pred_col].values)),
                })
    subgroup_df = pd.DataFrame(subgroup_rows)
    subgroup_df.to_csv(os.path.join(EVAL_DIR, "subgroup_errors.csv"), index=False)
    print(subgroup_df[subgroup_df["model_label"] == "RF (D+S+L)"].to_string(index=False))

    # --- Sensitivity Analysis: 10 Invalid (Negative) Physical_Activity_Hours Values ---
    print("\n=== SENSITIVITY ANALYSIS: HANDLING OF 10 NEGATIVE Physical_Activity_Hours ===")
    folds_train = splits.loc[train_mask, "cv_fold"].values
    cols_dsl = FEATURE_GROUPS["D+S+L"]

    strategies = [
        "Primary: Flag NaN + Median Impute",
        "Alt A: Clip negative to 0.0",
        "Alt B: Drop negative rows",
        "Alt C: Keep raw negative values",
    ]
    sens_rows = []
    for strat in strategies:
        df_s = df_raw_dedup.copy()
        tr_idx_all = np.where(train_mask.values)[0]
        te_idx_all = np.where(test_mask.values)[0]

        if strat.startswith("Primary"):
            df_s.loc[df_s["Physical_Activity_Hours"] < 0, "Physical_Activity_Hours"] = np.nan
        elif strat.startswith("Alt A"):
            df_s["Physical_Activity_Hours"] = df_s["Physical_Activity_Hours"].clip(lower=0.0)
        elif strat.startswith("Alt B"):
            valid_mask = df_s["Physical_Activity_Hours"] >= 0
            tr_idx_all = tr_idx_all[valid_mask.values[tr_idx_all]]
            te_idx_all = te_idx_all[valid_mask.values[te_idx_all]]
        elif strat.startswith("Alt C"):
            pass

        X_tr_s = df_s.iloc[tr_idx_all][cols_dsl].reset_index(drop=True)
        y_tr_s = df_s.iloc[tr_idx_all][TARGET].values
        f_tr_s = splits.iloc[tr_idx_all]["cv_fold"].values
        X_te_s = df_s.iloc[te_idx_all][cols_dsl].reset_index(drop=True)
        y_te_s = df_s.iloc[te_idx_all][TARGET].values

        for m_name in ["Ridge", "Random_Forest"]:
            best_p = selected_params["D+S+L"][m_name]
            fold_rmses = []
            for k in range(5):
                tr_k = np.where(f_tr_s != k)[0]
                va_k = np.where(f_tr_s == k)[0]
                p_k = build_pipeline(cols_dsl, m_name)
                p_k.set_params(**best_p)
                p_k.fit(X_tr_s.iloc[tr_k], y_tr_s[tr_k])
                fold_rmses.append(root_mean_squared_error(y_tr_s[va_k], p_k.predict(X_tr_s.iloc[va_k])))

            p_full = build_pipeline(cols_dsl, m_name)
            p_full.set_params(**best_p)
            p_full.fit(X_tr_s, y_tr_s)
            te_pred = p_full.predict(X_te_s)
            sens_rows.append({
                "strategy": strat,
                "model": m_name,
                "n_train": int(len(X_tr_s)),
                "n_test": int(len(X_te_s)),
                "cv_rmse_mean": float(np.mean(fold_rmses)),
                "cv_rmse_sd": float(np.std(fold_rmses, ddof=1)),
                "test_rmse": float(root_mean_squared_error(y_te_s, te_pred)),
                "test_mae": float(mean_absolute_error(y_te_s, te_pred)),
                "test_r2": float(r2_score(y_te_s, te_pred)),
            })

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(os.path.join(EVAL_DIR, "sensitivity_negative_pa.csv"), index=False)
    print(sens_df.to_string(index=False))

    # --- Residual Diagnostics Summary ---
    resid_summary = {}
    for label, col in [
        ("RF_DSL", "D+S+L__Random_Forest"),
        ("RF_DSL_Stress", "D+S+L+Stress__Random_Forest"),
        ("Ridge_DSL", "D+S+L__Ridge"),
        ("GB_DSL", "D+S+L__Gradient_Boosting"),
    ]:
        r = test_preds["y_true"].values - test_preds[col].values
        resid_summary[label] = {
            "mean": float(np.mean(r)),
            "sd": float(np.std(r, ddof=1)),
            "median": float(np.median(r)),
            "iqr": float(np.percentile(r, 75) - np.percentile(r, 25)),
            "min": float(np.min(r)),
            "max": float(np.max(r)),
            "pct_within_0_5": float(np.mean(np.abs(r) <= 0.5)),
            "pct_within_1_0": float(np.mean(np.abs(r) <= 1.0)),
        }
    with open(os.path.join(EVAL_DIR, "residual_summary.json"), "w") as f:
        json.dump(resid_summary, f, indent=2)

    print(f"\nSaved all evaluation tables to {EVAL_DIR} and trained model pipelines to {MODEL_DIR}.")


if __name__ == "__main__":
    main()
