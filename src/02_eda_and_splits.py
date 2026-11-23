"""
Step 2: Data Cleaning, Frozen Group-Aware Splits, Shared 5-Fold CV, and Training-Only EDA
DSC5001 Project - Team MindScope
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit, GroupKFold

RAW_PATH = os.path.join("data", "raw", "Student Social Media And Mental Health Impact.csv")
SPLIT_DIR = os.path.join("results", "splits")
EDA_DIR = os.path.join("results", "eda")
FIG_DIR = os.path.join("results", "figures")
for d in [SPLIT_DIR, EDA_DIR, FIG_DIR]:
    os.makedirs(d, exist_ok=True)

TARGET = "Mental_Health_Score"
DEMO_COLS = ["Age", "Gender", "Country", "Academic_Level"]
SM_COLS = ["Avg_Daily_Usage_Hours", "Daily_Unlocks", "Most_Used_Platform", "Purpose_Of_Use"]
LIFE_COLS = ["Study_Hours", "Physical_Activity_Hours", "Sleep_Hours_Per_Night"]
STRESS_COLS = ["Stress_Level"]
PRIMARY_PRED_COLS = DEMO_COLS + SM_COLS + LIFE_COLS
ALL_PRED_COLS = PRIMARY_PRED_COLS + STRESS_COLS


def main():
    df_raw = pd.read_csv(RAW_PATH)
    n_raw = len(df_raw)

    # 1. Deduplicate exact rows BEFORE splitting
    df = df_raw.drop_duplicates().reset_index(drop=True)
    n_dedup = len(df)
    n_dups_removed = n_raw - n_dedup

    # 2. Check missing target
    n_missing_target = int(df[TARGET].isna().sum())
    if n_missing_target > 0:
        df = df.dropna(subset=[TARGET]).reset_index(drop=True)

    # 3. Record negative Physical_Activity_Hours before flagging as NaN
    neg_mask = df["Physical_Activity_Hours"] < 0
    n_neg_pa = int(neg_mask.sum())
    neg_pa_records = df.loc[neg_mask, ["Physical_Activity_Hours", TARGET]].to_dict(orient="records")

    # 4. Build group IDs for repeated predictor profiles (across all predictors excluding target)
    # Using raw values before NaN flagging so identical profiles stay grouped
    profile_keys = df[PRIMARY_PRED_COLS].astype(str).agg("||".join, axis=1)
    group_ids, unique_profiles = pd.factorize(profile_keys)
    df["_profile_group"] = group_ids

    # Check group sizes > 1
    grp_counts = pd.Series(group_ids).value_counts()
    multi_groups = grp_counts[grp_counts > 1]
    print(f"Total deduplicated rows: {n_dedup}")
    print(f"Unique primary predictor profiles: {len(unique_profiles)}")
    print(f"Profiles appearing >1 time: {len(multi_groups)} (total rows in repeated profiles: {int(multi_groups.sum())})")

    # Also verify Stress_Level profile grouping
    profile_keys_all = df[ALL_PRED_COLS].astype(str).agg("||".join, axis=1)
    print(f"Unique all-predictor profiles (incl. Stress): {profile_keys_all.nunique()}")

    # 5. Locked 80/20 group-aware train-test split using seed 42
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(df, df[TARGET], groups=df["_profile_group"]))

    # Verify zero group leakage between train and test
    train_groups = set(df.iloc[train_idx]["_profile_group"])
    test_groups = set(df.iloc[test_idx]["_profile_group"])
    assert len(train_groups.intersection(test_groups)) == 0, "Group leakage detected between train and test!"

    # 6. Shared shuffled 5-fold CV on the 80% training set
    train_df_meta = df.iloc[train_idx].copy()
    gkf = GroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_labels = np.full(len(df), -1, dtype=int)
    for fold_i, (_, val_rel_idx) in enumerate(
        gkf.split(train_df_meta, train_df_meta[TARGET], groups=train_df_meta["_profile_group"])
    ):
        fold_labels[train_idx[val_rel_idx]] = fold_i

    # Verify zero group leakage across CV folds
    for f1 in range(5):
        g1 = set(df.loc[fold_labels == f1, "_profile_group"])
        for f2 in range(f1 + 1, 5):
            g2 = set(df.loc[fold_labels == f2, "_profile_group"])
            assert len(g1.intersection(g2)) == 0, f"Group leakage between fold {f1} and {f2}!"

    split_info = pd.DataFrame({
        "row_id_dedup": np.arange(len(df)),
        "split": np.where(np.isin(np.arange(len(df)), test_idx), "test", "train"),
        "cv_fold": fold_labels,
        "profile_group": df["_profile_group"].values,
        "neg_pa_flag": neg_mask.values,
    })
    split_info.to_csv(os.path.join(SPLIT_DIR, "split_indices.csv"), index=False)

    # Save cleaning & split log
    cleaning_log = {
        "raw_rows": n_raw,
        "exact_duplicates_removed": n_dups_removed,
        "dedup_rows": n_dedup,
        "missing_target_rows_removed": n_missing_target,
        "negative_physical_activity_flagged_as_missing": n_neg_pa,
        "negative_physical_activity_in_train": int(neg_mask.iloc[train_idx].sum()),
        "negative_physical_activity_in_test": int(neg_mask.iloc[test_idx].sum()),
        "negative_pa_samples": neg_pa_records,
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "test_fraction": float(len(test_idx) / len(df)),
        "cv_fold_sizes": {f"fold_{i}": int((fold_labels == i).sum()) for i in range(5)},
        "repeated_profile_groups": int(len(multi_groups)),
        "group_leakage_verified_zero": True,
        "seed": 42,
    }
    with open(os.path.join(SPLIT_DIR, "cleaning_and_split_log.json"), "w") as f:
        json.dump(cleaning_log, f, indent=2)

    print("\nSplit summary:")
    print(f"  Train: {len(train_idx)} ({len(train_idx)/len(df):.3%})")
    print(f"  Test:  {len(test_idx)} ({len(test_idx)/len(df):.3%})")
    print(f"  CV fold sizes: {cleaning_log['cv_fold_sizes']}")
    print(f"  Negative PA in train: {cleaning_log['negative_physical_activity_in_train']}, in test: {cleaning_log['negative_physical_activity_in_test']}")

    # 7. Training-set-only EDA (strictly no test set peeking)
    df_train = df.iloc[train_idx].copy()
    df_train.loc[df_train["Physical_Activity_Hours"] < 0, "Physical_Activity_Hours"] = np.nan

    # Summary stats by Stress_Level on training set
    stress_order = ["Low", "Medium", "High", "Very High"]
    stress_stats = (
        df_train.groupby("Stress_Level")[TARGET]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .reindex(stress_order)
    )
    stress_stats.to_csv(os.path.join(EDA_DIR, "train_target_by_stress.csv"))
    print("\nTraining Mental_Health_Score by Stress_Level:")
    print(stress_stats.to_string())

    # Summary stats by Academic_Level and Gender
    acad_stats = df_train.groupby("Academic_Level")[TARGET].agg(["count", "mean", "std", "median"])
    gender_stats = df_train.groupby("Gender")[TARGET].agg(["count", "mean", "std", "median"])
    acad_stats.to_csv(os.path.join(EDA_DIR, "train_target_by_academic_level.csv"))
    gender_stats.to_csv(os.path.join(EDA_DIR, "train_target_by_gender.csv"))

    # Numeric correlation matrix on training set
    num_cols = ["Age", "Avg_Daily_Usage_Hours", "Daily_Unlocks", "Study_Hours",
                "Physical_Activity_Hours", "Sleep_Hours_Per_Night", TARGET]
    corr_mat = df_train[num_cols].corr()
    corr_mat.to_csv(os.path.join(EDA_DIR, "train_correlation_matrix.csv"))
    print("\nTraining numeric correlation matrix:")
    print(corr_mat.round(3).to_string())

    # Check VIF / collinearity among numeric predictors on training set
    from sklearn.linear_model import LinearRegression
    X_num_clean = df_train[num_cols[:-1]].fillna(df_train[num_cols[:-1]].median())
    vifs = []
    for col in X_num_clean.columns:
        others = [c for c in X_num_clean.columns if c != col]
        r2 = LinearRegression().fit(X_num_clean[others], X_num_clean[col]).score(X_num_clean[others], X_num_clean[col])
        vifs.append({"feature": col, "R2_from_others": r2, "VIF": 1.0 / max(1e-12, 1.0 - r2)})
    vif_df = pd.DataFrame(vifs).sort_values("VIF", ascending=False)
    vif_df.to_csv(os.path.join(EDA_DIR, "train_numeric_vif.csv"), index=False)
    print("\nTraining numeric VIFs (collinearity check):")
    print(vif_df.to_string(index=False))

    # --- EDA Figure 1: Target distribution + Correlation Heatmap + Stress overlap ---
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # Panel A: Target distribution
    sns.histplot(df_train[TARGET], bins=30, kde=True, color="#2B5B84", ax=axes[0])
    axes[0].axvline(df_train[TARGET].mean(), color="#D62728", linestyle="--", lw=1.8,
                    label=f"Mean = {df_train[TARGET].mean():.2f}")
    axes[0].set_title("A. Target Distribution (Train Set, n=3,998)", fontweight="bold")
    axes[0].set_xlabel("Mental Health Score")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    # Panel B: Correlation heatmap
    short_names = {
        "Age": "Age",
        "Avg_Daily_Usage_Hours": "SM Usage (h)",
        "Daily_Unlocks": "Unlocks",
        "Study_Hours": "Study (h)",
        "Physical_Activity_Hours": "Activity (h)",
        "Sleep_Hours_Per_Night": "Sleep (h)",
        TARGET: "MH Score",
    }
    corr_renamed = corr_mat.rename(index=short_names, columns=short_names)
    mask = np.triu(np.ones_like(corr_renamed, dtype=bool), k=1)
    sns.heatmap(corr_renamed, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, square=True, cbar_kws={"shrink": 0.8}, ax=axes[1])
    axes[1].set_title("B. Numeric Correlations (Train Set)", fontweight="bold")

    # Panel C: Mental Health Score by Stress_Level
    sns.boxplot(data=df_train, x="Stress_Level", y=TARGET, order=stress_order,
                hue="Stress_Level", palette="YlOrRd", legend=False, ax=axes[2])
    axes[2].set_title("C. Target Overlap with Stress Level (Train Set)", fontweight="bold")
    axes[2].set_xlabel("Stress Level (Excluded from Primary Analysis)")
    axes[2].set_ylabel("Mental Health Score")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_eda_overview.png"), dpi=220, bbox_inches="tight")
    plt.close()

    # --- EDA Figure 2: Scatter relationships with Mental_Health_Score ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    plot_vars = [
        ("Avg_Daily_Usage_Hours", "Social Media Usage (hrs/day)"),
        ("Daily_Unlocks", "Daily Phone Unlocks"),
        ("Sleep_Hours_Per_Night", "Sleep Hours per Night"),
        ("Study_Hours", "Study Hours per Day"),
        ("Physical_Activity_Hours", "Physical Activity (hrs/day, cleaned)"),
        ("Age", "Age (years)"),
    ]
    for ax, (col, label) in zip(axes.flat, plot_vars):
        sns.regplot(data=df_train, x=col, y=TARGET, scatter_kws={"alpha": 0.15, "s": 12, "color": "#2B5B84"},
                    line_kws={"color": "#D62728", "lw": 2}, order=2, ci=None, ax=ax)
        r = df_train[[col, TARGET]].corr().iloc[0, 1]
        ax.set_title(f"{label} (r = {r:+.2f})", fontweight="bold")
        ax.set_xlabel(label)
        ax.set_ylabel("Mental Health Score")
    plt.suptitle("Bivariate Relationships with Mental Health Score (Training Set, Quadratic Fit)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_bivariate_relationships.png"), dpi=220, bbox_inches="tight")
    plt.close()

    print(f"\nSaved split files to {SPLIT_DIR}, EDA tables to {EDA_DIR}, and figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
