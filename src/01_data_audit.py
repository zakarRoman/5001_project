"""
Step 1: Data Audit, Provenance Check, and Data Dictionary Generation
DSC5001 Project - Team MindScope
"""
import json
import os
import hashlib
import pandas as pd
import numpy as np

RAW_PATH = os.path.join("data", "raw", "Student Social Media And Mental Health Impact.csv")
OUT_DIR = os.path.join("results", "audit")
os.makedirs(OUT_DIR, exist_ok=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    df = pd.read_csv(RAW_PATH)
    print(f"Shape: {df.shape}")
    print(f"SHA256: {sha256_file(RAW_PATH)}")
    print("\nColumns and dtypes:")
    for col in df.columns:
        print(f"  - {col}: {df[col].dtype} | nunique={df[col].nunique()} | nulls={df[col].isna().sum()}")

    print("\nFirst 5 rows:")
    print(df.head().to_string())

    # Exact duplicates
    n_exact_dup = int(df.duplicated().sum())
    dup_rows = df[df.duplicated(keep=False)]
    print(f"\nExact duplicate rows (count of extra copies): {n_exact_dup}")
    if n_exact_dup > 0:
        print(dup_rows.to_string())

    # Deduplicated dataframe
    df_dedup = df.drop_duplicates().reset_index(drop=True)
    print(f"\nShape after exact deduplication: {df_dedup.shape}")

    # Check numeric summaries and impossible values
    num_cols = df_dedup.select_dtypes(include=[np.number]).columns.tolist()
    print("\nNumeric summary (after exact deduplication):")
    desc = df_dedup[num_cols].describe().T
    desc["n_negative"] = [(df_dedup[c] < 0).sum() for c in num_cols]
    desc["n_zero"] = [(df_dedup[c] == 0).sum() for c in num_cols]
    print(desc[["count", "mean", "std", "min", "25%", "50%", "75%", "max", "n_negative", "n_zero"]].to_string())

    # Check categorical distributions
    cat_cols = df_dedup.select_dtypes(exclude=[np.number]).columns.tolist()
    print("\nCategorical distributions (after exact deduplication):")
    cat_summary = {}
    for c in cat_cols:
        vc = df_dedup[c].value_counts(dropna=False)
        cat_summary[c] = vc.to_dict()
        print(f"\n  {c} (nunique={len(vc)}):")
        print(vc.to_string())

    # Check repeated predictor profiles (all columns except target)
    target_col = "Mental_Health_Score"
    pred_cols_all = [c for c in df_dedup.columns if c != target_col]
    pred_cols_no_stress = [c for c in pred_cols_all if c != "Stress_Level"]
    n_dup_pred_all = int(df_dedup.duplicated(subset=pred_cols_all).sum())
    n_dup_pred_no_stress = int(df_dedup.duplicated(subset=pred_cols_no_stress).sum())
    print(f"\nRepeated predictor profiles (all predictors): {n_dup_pred_all}")
    print(f"Repeated predictor profiles (excluding Stress_Level): {n_dup_pred_no_stress}")

    # Check correlations with target (quick leakage/synthetic check)
    print("\nPearson correlations with Mental_Health_Score (numeric columns):")
    corrs = df_dedup[num_cols].corr()[target_col].sort_values(ascending=False)
    print(corrs.to_string())

    # Check simple OLS R^2 on numeric features (diagnostic for synthetic/formula data)
    from sklearn.linear_model import LinearRegression
    X_num = df_dedup[[c for c in num_cols if c != target_col]].copy()
    y = df_dedup[target_col].values
    lr_all = LinearRegression().fit(X_num, y)
    r2_all = lr_all.score(X_num, y)
    X_num_ns = X_num.drop(columns=["Stress_Level"], errors="ignore")
    lr_ns = LinearRegression().fit(X_num_ns, y)
    r2_ns = lr_ns.score(X_num_ns, y)
    print(f"\nDiagnostic OLS R^2 (numeric w/ Stress): {r2_all:.6f}")
    print(f"Diagnostic OLS R^2 (numeric w/o Stress): {r2_ns:.6f}")

    # Save audit JSON & data dictionary CSV
    audit = {
        "raw_file": RAW_PATH,
        "sha256": sha256_file(RAW_PATH),
        "raw_shape": list(df.shape),
        "total_missing_cells": int(df.isna().sum().sum()),
        "exact_duplicate_rows": n_exact_dup,
        "dedup_shape": list(df_dedup.shape),
        "negative_physical_activity_count": int((df_dedup["Physical_Activity_Hours"] < 0).sum()),
        "negative_physical_activity_values": df_dedup.loc[df_dedup["Physical_Activity_Hours"] < 0, "Physical_Activity_Hours"].tolist(),
        "target_min": float(df_dedup[target_col].min()),
        "target_max": float(df_dedup[target_col].max()),
        "target_mean": float(df_dedup[target_col].mean()),
        "target_std": float(df_dedup[target_col].std()),
        "repeated_predictor_profiles_all": n_dup_pred_all,
        "repeated_predictor_profiles_no_stress": n_dup_pred_no_stress,
        "diagnostic_ols_r2_with_stress": float(r2_all),
        "diagnostic_ols_r2_without_stress": float(r2_ns),
        "columns": list(df.columns),
        "categorical_counts": cat_summary,
    }
    with open(os.path.join(OUT_DIR, "audit_summary.json"), "w") as f:
        json.dump(audit, f, indent=2)

    # Build data dictionary
    dict_rows = []
    for col in df.columns:
        is_num = pd.api.types.is_numeric_dtype(df_dedup[col])
        if is_num:
            vals = f"[{df_dedup[col].min():.3g}, {df_dedup[col].max():.3g}] (mean={df_dedup[col].mean():.2f}, sd={df_dedup[col].std():.2f})"
        else:
            vals = ", ".join(map(str, df_dedup[col].unique().tolist()))
        dict_rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "missing_raw": int(df[col].isna().sum()),
            "nunique_dedup": int(df_dedup[col].nunique()),
            "range_or_categories": vals,
        })
    pd.DataFrame(dict_rows).to_csv(os.path.join(OUT_DIR, "data_dictionary.csv"), index=False)
    print(f"\nSaved audit_summary.json and data_dictionary.csv to {OUT_DIR}")


if __name__ == "__main__":
    main()
