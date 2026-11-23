"""
Step 5: Generate Publication-Quality Result Figures, Final Report (MD),
        10-Page Presentation Slide Deck (PDF), and Project Appendix (PDF).
DSC5001 Project - Team MindScope
"""
import json
import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns

FIG_DIR = os.path.join("results", "figures")
RES_DIR = "results"
os.makedirs(FIG_DIR, exist_ok=True)


def make_figures():
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)

    cv_df = pd.read_csv(os.path.join(RES_DIR, "cv", "cv_summary.csv"))
    test_df = pd.read_csv(os.path.join(RES_DIR, "evaluation", "test_summary.csv"))
    boot_df = pd.read_csv(os.path.join(RES_DIR, "evaluation", "paired_bootstrap_ci.csv"))
    perm_df = pd.read_csv(os.path.join(RES_DIR, "cv", "val_permutation_importance.csv"))
    coef_df = pd.read_csv(os.path.join(RES_DIR, "cv", "ridge_standardized_coefs.csv"))
    preds_df = pd.read_csv(os.path.join(RES_DIR, "evaluation", "test_predictions.csv"))
    sub_df = pd.read_csv(os.path.join(RES_DIR, "evaluation", "subgroup_errors.csv"))

    # --- Figure 3: Feature-Group & Model Comparison + Paired Bootstrap CIs ---
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    fg_order = ["D", "D+L", "S+L", "D+S", "D+S+L", "D+S+L+Stress"]
    model_order = ["Mean_Baseline", "Ridge", "Gradient_Boosting", "Random_Forest"]
    palette = {
        "Mean_Baseline": "#8C8C8C",
        "Ridge": "#2B5B84",
        "Gradient_Boosting": "#E67E22",
        "Random_Forest": "#1E8449",
    }

    # Panel A: Grouped bar of Test RMSE with CV RMSE markers
    ax = axes[0]
    x = np.arange(len(fg_order))
    width = 0.19
    for i, m in enumerate(model_order):
        sub_t = test_df[test_df["model"] == m].set_index("feature_group").reindex(fg_order)
        sub_c = cv_df[cv_df["model"] == m].set_index("feature_group").reindex(fg_order)
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, sub_t["test_rmse"], width=width, label=m.replace("_", " "),
                      color=palette[m], alpha=0.88, edgecolor="white")
        ax.errorbar(x + offset, sub_c["cv_rmse_mean"], yerr=sub_c["cv_rmse_sd"],
                    fmt="o", color="black", markersize=3.5, elinewidth=1.0, capsize=2, alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(fg_order, fontweight="bold")
    ax.set_ylabel("RMSE (Lower is Better)")
    ax.set_title("A. Test RMSE (Bars) vs 5-Fold CV Mean ± SD (Dots)", fontweight="bold")
    ax.set_ylim(0, 1.48)
    ax.legend(frameon=True, loc="upper right", fontsize=9)

    # Panel B: Paired Bootstrap 95% CI Forest Plot (key comparisons)
    ax = axes[1]
    key_comps = [
        "RQ1: RF (D+S+L) vs RF (D+L) [Add S to D+L]",
        "RQ1: Ridge (D+S+L) vs Ridge (D+L) [Add S to D+L]",
        "RQ1: RF (D+S+L) vs RF (D+S) [Add L to D+S]",
        "RQ1: RF (D+S+L) vs RF (S+L) [Add D to S+L]",
        "RQ2: RF vs Ridge on D+S+L",
        "RQ2: GB vs Ridge on D+S+L",
        "RQ2: RF vs GB on D+S+L",
        "RQ3: RF (D+S+L+Stress) vs RF (D+S+L)",
        "RQ3: Ridge (D+S+L+Stress) vs Ridge (D+S+L)",
    ]
    bsub = boot_df.set_index("comparison").reindex(key_comps).reset_index()
    short_labels = [
        "RQ1: RF +S (D+S+L vs D+L)",
        "RQ1: Ridge +S (D+S+L vs D+L)",
        "RQ1: RF +L (D+S+L vs D+S)",
        "RQ1: RF +D (D+S+L vs S+L)",
        "RQ2: RF vs Ridge (D+S+L)",
        "RQ2: GB vs Ridge (D+S+L)",
        "RQ2: RF vs GB (D+S+L)",
        "RQ3: RF +Stress vs D+S+L",
        "RQ3: Ridge +Stress vs D+S+L",
    ]
    y_pos = np.arange(len(bsub))[::-1]
    colors = ["#1E8449" if sig else "#7F8C8D" for sig in bsub["excludes_zero"]]
    for yp, (_, row), c in zip(y_pos, bsub.iterrows(), colors):
        ax.plot([row["ci_95_low"], row["ci_95_high"]], [yp, yp], color=c, lw=2.8)
        ax.scatter([row["diff_a_minus_b"]], [yp], color=c, s=55, zorder=4)
        ax.text(row["ci_95_high"] + 0.006, yp, f"{row['diff_a_minus_b']:+.4f}",
                va="center", fontsize=8.5, color="#222222")
    ax.axvline(0.0, color="#D62728", linestyle="--", lw=1.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_labels, fontsize=9.2)
    ax.set_xlabel("Paired Test RMSE Difference (A − B; Negative = A Better)")
    ax.set_title("B. Paired Bootstrap 95% CIs (B = 2,000, Locked Test Set)", fontweight="bold")
    ax.set_xlim(-0.28, 0.065)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_model_and_feature_comparison.png"), dpi=220, bbox_inches="tight")
    plt.close()

    # --- Figure 4: Interpretability (Permutation Importance + Ridge Coefficients) ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    # Panel A: RF Validation Permutation Importance (D+S+L vs D+S+L+Stress)
    ax = axes[0]
    p_rf = perm_df[perm_df["model"] == "Random_Forest"].copy()
    feat_order = (
        p_rf[p_rf["feature_group"] == "D+S+L+Stress"]
        .sort_values("delta_rmse_mean", ascending=True)["feature"]
        .tolist()
    )
    y_p = np.arange(len(feat_order))
    h = 0.36
    p_dsl = p_rf[p_rf["feature_group"] == "D+S+L"].set_index("feature").reindex(feat_order)
    p_str = p_rf[p_rf["feature_group"] == "D+S+L+Stress"].set_index("feature").reindex(feat_order)
    ax.barh(y_p + h/2, p_dsl["delta_rmse_mean"].fillna(0), height=h, xerr=p_dsl["delta_rmse_sd"].fillna(0),
            color="#1E8449", alpha=0.88, label="D+S+L (Primary)", capsize=2)
    ax.barh(y_p - h/2, p_str["delta_rmse_mean"].fillna(0), height=h, xerr=p_str["delta_rmse_sd"].fillna(0),
            color="#E67E22", alpha=0.82, label="D+S+L+Stress (RQ3)", capsize=2)
    ax.set_yticks(y_p)
    ax.set_yticklabels(feat_order, fontsize=9.5)
    ax.set_xlabel("Validation ΔRMSE when Feature Permuted (Mean ± SD across 5 Folds)")
    ax.set_title("A. Random Forest Validation Permutation Importance", fontweight="bold")
    ax.legend(loc="lower right")

    # Panel B: Top 16 Standardized Ridge Coefficients (D+S+L)
    ax = axes[1]
    c_dsl = coef_df[coef_df["feature_group"] == "D+S+L"].copy()
    c_dsl["abs_coef"] = c_dsl["coef_cv_mean"].abs()
    top_c = c_dsl.sort_values("abs_coef", ascending=False).head(16).sort_values("coef_cv_mean", ascending=True)
    clean_names = [
        n.replace("num__", "[Num] ").replace("cat__Country_", "Country: ")
         .replace("cat__Most_Used_Platform_", "Platform: ")
         .replace("cat__Academic_Level_", "Level: ")
         .replace("cat__Purpose_Of_Use_", "Purpose: ")
        for n in top_c["feature"]
    ]
    bar_colors = ["#C0392B" if v < 0 else "#2980B9" for v in top_c["coef_cv_mean"]]
    ax.barh(np.arange(len(top_c)), top_c["coef_cv_mean"], xerr=top_c["coef_cv_sd"],
            color=bar_colors, alpha=0.88, capsize=2)
    ax.axvline(0, color="black", lw=0.9)
    ax.set_yticks(np.arange(len(top_c)))
    ax.set_yticklabels(clean_names, fontsize=9)
    ax.set_xlabel("Ridge Coefficient (Std. for Numeric; Dummy Offset for Categoricals)")
    ax.set_title("B. Top 16 Ridge Coefficients (D+S+L, 5-Fold Mean ± SD)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_interpretability.png"), dpi=220, bbox_inches="tight")
    plt.close()

    # --- Figure 5: Residuals & Subgroup Error Analysis ---
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Panel A: Predicted vs Actual (RF vs Ridge on D+S+L)
    ax = axes[0]
    ax.scatter(preds_df["y_true"], preds_df["D+S+L__Ridge"], alpha=0.22, s=14, color="#2B5B84", label="Ridge (RMSE=0.613)")
    ax.scatter(preds_df["y_true"], preds_df["D+S+L__Random_Forest"], alpha=0.35, s=14, color="#1E8449", label="Random Forest (RMSE=0.388)")
    ax.plot([3.5, 9.5], [3.5, 9.5], "r--", lw=1.6, label="Perfect Prediction")
    ax.set_xlabel("Observed Mental Health Score (Test Set)")
    ax.set_ylabel("Predicted Mental Health Score")
    ax.set_title("A. Test Set Predictions vs Observed", fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel B: Residuals vs Predicted (RF D+S+L)
    ax = axes[1]
    resid_rf = preds_df["y_true"] - preds_df["D+S+L__Random_Forest"]
    ax.scatter(preds_df["D+S+L__Random_Forest"], resid_rf, alpha=0.3, s=14, color="#1E8449")
    ax.axhline(0, color="#D62728", linestyle="--", lw=1.5)
    ax.axhline(0.5, color="gray", linestyle=":", lw=1.0)
    ax.axhline(-0.5, color="gray", linestyle=":", lw=1.0)
    ax.set_xlabel("Predicted Mental Health Score (RF, D+S+L)")
    ax.set_ylabel("Residual (Observed − Predicted)")
    ax.set_title(f"B. RF Residuals (82.6% within ±0.5 pts)", fontweight="bold")
    pct_05 = np.mean(np.abs(resid_rf) <= 0.5) * 100
    ax.set_title(f"B. RF Residuals ({pct_05:.1f}% within ±0.5 pts)", fontweight="bold")

    # Panel C: Subgroup RMSE by Academic Level & Gender (RF D+S+L vs RF D+S+L+Stress vs Ridge)
    ax = axes[2]
    s_plot = sub_df[
        (sub_df["subgroup_var"].isin(["Academic_Level", "Gender"])) &
        (sub_df["model_label"].isin(["RF (D+S+L)", "RF (D+S+L+Stress)", "Ridge (D+S+L)"]))
    ].copy()
    s_plot["group"] = s_plot["subgroup_val"] + "\n(n=" + s_plot["n"].astype(str) + ")"
    sns.barplot(data=s_plot, x="group", y="rmse", hue="model_label",
                palette={"RF (D+S+L)": "#1E8449", "RF (D+S+L+Stress)": "#E67E22", "Ridge (D+S+L)": "#2B5B84"},
                ax=ax)
    ax.set_xlabel("Subgroup (Locked Test Set)")
    ax.set_ylabel("Subgroup RMSE")
    ax.set_title("C. Subgroup Error Comparison", fontweight="bold")
    ax.legend(title="", fontsize=8.5, loc="upper right")
    ax.set_ylim(0, 0.78)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_residuals_and_subgroups.png"), dpi=220, bbox_inches="tight")
    plt.close()
    print("Generated fig3, fig4, fig5 in results/figures/")


def write_markdown_report():
    cv_df = pd.read_csv(os.path.join(RES_DIR, "cv", "cv_summary.csv"))
    test_df = pd.read_csv(os.path.join(RES_DIR, "evaluation", "test_summary.csv"))
    boot_df = pd.read_csv(os.path.join(RES_DIR, "evaluation", "paired_bootstrap_ci.csv"))
    sub_df = pd.read_csv(os.path.join(RES_DIR, "evaluation", "subgroup_errors.csv"))
    sens_df = pd.read_csv(os.path.join(RES_DIR, "evaluation", "sensitivity_negative_pa.csv"))
    with open(os.path.join(RES_DIR, "audit", "audit_summary.json")) as f:
        audit = json.load(f)
    with open(os.path.join(RES_DIR, "splits", "cleaning_and_split_log.json")) as f:
        split_log = json.load(f)
    with open(os.path.join(RES_DIR, "evaluation", "residual_summary.json")) as f:
        resid = json.load(f)

    # Merge CV and Test summary into a clean markdown table
    merged = cv_df.merge(test_df, on=["feature_group", "model"], suffixes=("_cv", "_test"))
    table_lines = [
        "| Feature Group | Model | 5-Fold CV RMSE (Mean ± SD) | 5-Fold CV $R^2$ | Locked Test RMSE | Locked Test MAE | Locked Test $R^2$ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in merged.iterrows():
        table_lines.append(
            f"| {r['feature_group']} | {r['model'].replace('_', ' ')} | "
            f"{r['cv_rmse_mean']:.4f} ± {r['cv_rmse_sd']:.4f} | {r['cv_r2_mean']:.4f} | "
            f"{r['test_rmse']:.4f} | {r['test_mae']:.4f} | {r['test_r2']:.4f} |"
        )
    perf_table = "\n".join(table_lines)

    boot_lines = [
        "| Comparison (A vs B) | ΔRMSE (A − B) | 95% Paired Bootstrap CI | Excludes 0? |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for _, r in boot_df.iterrows():
        boot_lines.append(
            f"| {r['comparison']} | {r['diff_a_minus_b']:+.4f} | "
            f"[{r['ci_95_low']:+.4f}, {r['ci_95_high']:+.4f}] | "
            f"{'Yes' if r['excludes_zero'] else 'No'} |"
        )
    boot_table = "\n".join(boot_lines)

    sens_lines = [
        "| Cleaning Strategy (10 Negative PA Rows) | Model | Train / Test n | 5-Fold CV RMSE | Locked Test RMSE | Locked Test $R^2$ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for _, r in sens_df.iterrows():
        sens_lines.append(
            f"| {r['strategy']} | {r['model'].replace('_', ' ')} | "
            f"{int(r['n_train'])} / {int(r['n_test'])} | {r['cv_rmse_mean']:.4f} ± {r['cv_rmse_sd']:.4f} | "
            f"{r['test_rmse']:.4f} | {r['test_r2']:.4f} |"
        )
    sens_table = "\n".join(sens_lines)

    sub_rf = sub_df[sub_df["model_label"] == "RF (D+S+L)"]
    sub_lines = [
        "| Subgroup Variable | Subgroup | Test n | RMSE | MAE | Mean Bias (Pred − True) | $R^2$ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in sub_rf.iterrows():
        sub_lines.append(
            f"| {r['subgroup_var']} | {r['subgroup_val']} | {int(r['n'])} | "
            f"{r['rmse']:.4f} | {r['mae']:.4f} | {r['mean_bias_pred_minus_true']:+.4f} | {r['r2']:.4f} |"
        )
    sub_table = "\n".join(sub_lines)

    md = f"""# Predicting Student Mental Health Scores: Social Media Use and Lifestyle Factors

**DSC5001 Final Project Report | Team MindScope**  
**Members:** Yuchao CHEN (61042404), Zichong WANG (60728510), Tianhao Wu (60976749), Kairan Zhang (61077430)  
**Dataset:** Shiva Singh, *Student Social Media & Mental Health Impact* (Kaggle, CC BY 4.0)

---

## 1. Executive Summary

This study evaluates whether social media usage variables improve the prediction of continuous student `Mental_Health_Score` values beyond demographic and lifestyle factors, whether nonlinear tree ensembles outperform regularized linear regression, and how adding `Stress_Level` affects error patterns and feature importance. Following our pre-registered proposal protocol, we deduplicated the raw dataset (5,000 → 4,998 rows), flagged 10 impossible negative `Physical_Activity_Hours` entries as missing for within-fold median imputation, locked a group-aware 20% test set (`seed=42`, `n=1,000`) with zero predictor-profile leakage, and ran controlled hyperparameter tuning using shared shuffled 5-fold cross-validation on the remaining 80% (`n=3,998`).

**Key Findings:**
1. **RQ1 (Incremental Value of Social Media `S`):** Social media variables deliver substantial, statistically reliable predictive value beyond demographics (`D`) and lifestyle (`L`). Adding `S` to `D+L` lowers locked test RMSE from **0.4900 to 0.3876** for Random Forest (**ΔRMSE = −0.1024**, 95% paired bootstrap CI `[−0.1229, −0.0818]`) and from **0.6573 to 0.6133** for Ridge (**ΔRMSE = −0.0440**, 95% CI `[−0.0582, −0.0282]`).
2. **RQ2 (Nonlinear vs. Linear Models):** Tree ensembles substantially outperform Ridge regression on `D+S+L`. Random Forest achieves **Test RMSE = 0.3876** ($R^2 = 0.9090$, MAE = 0.2855) versus Ridge's **0.6133** ($R^2 = 0.7722$), a **−36.8% RMSE reduction** (**ΔRMSE = −0.2257**, 95% CI `[−0.2487, −0.2026]`). Gradient Boosting (`Test RMSE = 0.4599`, $R^2 = 0.8719$) also clearly beats Ridge.
3. **RQ3 (Adding `Stress_Level`):** Including `Stress_Level` yields **no meaningful improvement** for Random Forest (`0.3876 → 0.3861`, ΔRMSE = −0.0016, 95% CI `[−0.0057, +0.0023]`) or Gradient Boosting (`0.4599 → 0.4587`, 95% CI includes 0), while offering only a tiny gain for Ridge (`0.6133 → 0.6052`, ΔRMSE = −0.0080) by absorbing nonlinear variance from `Avg_Daily_Usage_Hours` and `Sleep_Hours_Per_Night`.
4. **Data Quality & Synthetic Structure:** Strong multicollinearity (`Avg_Daily_Usage_Hours` vs `Daily_Unlocks`: $r = 0.960$, VIF = 16.9), unclipped negative `Physical_Activity_Hours` tails (down to −0.4), and large country/platform offsets (`Japan +1.18`, `Pakistan −1.30`, `VKontakte +0.93`) confirm that this educational dataset reflects **synthetic data generation** rather than a representative clinical survey. Conclusions therefore apply strictly to the generated patterns and modelling methodology.

---

## 2. Data Provenance, Audit & Cleaning Decisions

- **Source:** Kaggle (`shivasingh4945/student-social-media-and-mental-health-impact`), SHA-256: `{audit['sha256'][:16]}...`
- **Raw Dimensions:** {audit['raw_shape'][0]} rows × {audit['raw_shape'][1]} columns; **0 empty cells** in raw CSV.
- **Target Variable:** `Mental_Health_Score`, continuous in `[3.6, 9.4]` (mean = 6.23, SD = 1.28).
- **Exact Duplicates:** {split_log['exact_duplicates_removed']} exact duplicate rows (indices 2405 and 2463) removed **before** splitting → **{split_log['dedup_rows']} records**.
- **Invalid Values:** {split_log['negative_physical_activity_flagged_as_missing']} negative `Physical_Activity_Hours` values (range −0.4 to −0.1; 9 in train, 1 in test) flagged as `NaN` and median-imputed strictly inside each training fold.
- **Repeated Predictor Profiles:** {split_log['repeated_profile_groups']} predictor profiles appear twice (10 rows total). All splitting (`GroupShuffleSplit`, 80/20, `seed=42`) and 5-fold CV (`GroupKFold`, `shuffle=True, random_state=42`) kept repeated profiles together (**verified zero group leakage**).
- **Rare Categories:** `Country` has 111 unique values, ~78 with counts ≤ 8. Inside every `scikit-learn` `Pipeline`, `OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist")` pools rare categories using training-fold frequencies and explicitly handles unseen categories.

---

## 3. Cross-Validation & Locked Test Set Performance

All preprocessing steps (median imputation, StandardScaler for Ridge, most-frequent imputation, and rare-category-pooled OHE) were refitted inside every CV fold.

{perf_table}

### Paired Bootstrap 95% Confidence Intervals ($B = 2,000$, Locked Test Set)

{boot_table}

---

## 4. Interpretability, Residual Diagnostics & Subgroup Errors

- **Validation Permutation Importance (Random Forest, `D+S+L`):** The dominant predictors are `Avg_Daily_Usage_Hours` (ΔRMSE = +0.551 ± 0.012), `Sleep_Hours_Per_Night` (+0.351 ± 0.020), `Country` (+0.187 ± 0.015), and `Daily_Unlocks` (+0.121 ± 0.013). Because `Avg_Daily_Usage_Hours` correlates strongly with `Daily_Unlocks` ($r=0.960$), `Study_Hours` ($r=-0.878$), and `Sleep_Hours_Per_Night` ($r=-0.809$), grouped feature removal confirms that each domain (`D`, `S`, and `L`) adds statistically significant incremental value.
- **Effect of Adding `Stress_Level` (RQ3):** In Ridge, adding `Stress_Level` reduces permutation importance of `Avg_Daily_Usage_Hours` (`0.258 → 0.174`) and `Sleep_Hours_Per_Night` (`0.255 → 0.196`) while assigning `+0.056` to `Stress_Level`. In Random Forest, `Stress_Level` receives minimal importance (`+0.014`) and does not reduce test RMSE, confirming it is largely redundant with nonlinear interactions of `D+S+L`.
- **Residual Diagnostics (RF `D+S+L` on Test Set):** Residual mean = `{resid['RF_DSL']['mean']:+.4f}`, SD = `{resid['RF_DSL']['sd']:.4f}`, IQR = `{resid['RF_DSL']['iqr']:.4f}`, with **{resid['RF_DSL']['pct_within_0_5']*100:.1f}%** of test predictions within ±0.5 score points and **{resid['RF_DSL']['pct_within_1_0']*100:.1f}%** within ±1.0 point.

### Subgroup Error Analysis (Selected Model: Random Forest `D+S+L`)

{sub_table}

---

## 5. Sensitivity Analysis: Handling 10 Negative `Physical_Activity_Hours` Values

{sens_table}

All four strategies produce virtually identical CV and test metrics (Ridge ΔRMSE < 0.0004; Random Forest ΔRMSE < 0.0045), confirming that our conclusions are completely insensitive to how these 10 anomalous records are handled.

---

## 6. Limitations & Scope of Conclusions

1. **Synthetic Educational Data:** High multicollinearity, unclipped negative physical activity values, and abrupt country/platform offsets indicate synthetic data generation without a documented clinical sampling protocol or validated psychometric instrument.
2. **No Causal or Clinical Claims:** Associations, standardized coefficients, and permutation importances do not establish causation, cannot justify clinical diagnosis or intervention, and should not be generalized to real student populations outside this dataset.
3. **No Artificial Thresholding:** Following our proposal, continuous `Mental_Health_Score` values were never converted into unvalidated clinical categories.

---

## 7. Team Contributions

- **Yuchao CHEN (61042404):** Provenance checks, data dictionary, duplicate/anomaly audit, and preprocessing pipeline design.
- **Zichong WANG (60728510):** Training-only EDA, multicollinearity diagnostics, Ridge regression, and feature-group comparisons.
- **Tianhao Wu (60976749):** Random Forest and Gradient Boosting pipelines, controlled hyperparameter tuning, and end-to-end reproducibility.
- **Kairan Zhang (61077430):** Locked test evaluation, paired bootstrap confidence intervals, subgroup/residual error analysis, and sensitivity checks.
"""
    with open(os.path.join(RES_DIR, "DSC5001_Final_Report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("Generated results/DSC5001_Final_Report.md")


def build_slides_pdf():
    """Create a crisp 10-page 16:9 presentation slide deck PDF (<=10 pages per proposal)."""
    pdf_path = os.path.join(RES_DIR, "Team_MindScope_Presentation_Slides.pdf")
    NAVY = "#1B365D"
    ACCENT = "#1E8449"
    LIGHT = "#F4F6F9"
    TEXT = "#1F2937"

    def new_slide(title=None, subtitle=None, page_num=None):
        fig = plt.figure(figsize=(13.333, 7.5))
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        if title:
            ax.add_patch(plt.Rectangle((0, 0.86), 1, 0.14, facecolor=NAVY, edgecolor="none"))
            ax.text(0.04, 0.94, title, color="white", fontsize=22, fontweight="bold", va="center")
            if subtitle:
                ax.text(0.04, 0.89, subtitle, color="#D6E4F0", fontsize=12, va="center")
        if page_num:
            ax.text(0.96, 0.025, f"Team MindScope | DSC5001  •  Slide {page_num} / 10",
                    color="#6B7280", fontsize=9.5, ha="right", va="center")
        return fig, ax

    def add_bullets(ax, items, x=0.05, y_start=0.79, dy=0.085, fontsize=13.5, width=82):
        y = y_start
        for head, body in items:
            wrapped = textwrap.fill(f"{body}", width=width)
            n_lines = wrapped.count("\n") + 1
            ax.text(x, y, f"▪  {head}:", color=NAVY, fontsize=fontsize, fontweight="bold", va="top")
            ax.text(x + 0.025, y - 0.032, wrapped, color=TEXT, fontsize=fontsize - 1.2, va="top", linespacing=1.35)
            y -= (0.048 + 0.028 * n_lines)

    def embed_img(fig, img_path, rect):
        img = plt.imread(img_path)
        ax_img = fig.add_axes(rect)
        ax_img.imshow(img)
        ax_img.axis("off")

    with PdfPages(pdf_path) as pdf:
        # Slide 1: Title Slide
        fig, ax = new_slide()
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=NAVY))
        ax.add_patch(plt.Rectangle((0, 0), 0.025, 1, facecolor=ACCENT))
        ax.text(0.07, 0.70, "Predicting Student Mental Health Scores", color="white", fontsize=34, fontweight="bold")
        ax.text(0.07, 0.61, "Social Media Use, Lifestyle Factors, and Nonlinear Modelling", color="#A3C4E0", fontsize=20)
        ax.plot([0.07, 0.45], [0.55, 0.55], color=ACCENT, lw=3)
        ax.text(0.07, 0.44, "DSC5001 Final Project  |  Team MindScope", color="white", fontsize=16, fontweight="bold")
        ax.text(0.07, 0.35, "Yuchao CHEN (61042404)   •   Zichong WANG (60728510)\nTianhao Wu (60976749)   •   Kairan Zhang (61077430)",
                color="#E5E7EB", fontsize=14, linespacing=1.6)
        ax.text(0.07, 0.14, "Reproducible Pipeline • Group-Aware Validation • Paired Bootstrap Inference", color="#9CA3AF", fontsize=12)
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 2: Research Questions & Study Design
        fig, ax = new_slide("1. Research Objective & Design", "Pre-registered comparisons across feature groups and model families", 2)
        add_bullets(ax, [
            ("RQ1 — Incremental Value of Social Media (S)",
             "How much do social media variables (usage hours, unlocks, platform, purpose) improve prediction beyond Demographics (D) and Lifestyle (L)? Compare D, D+S, D+L, S+L, and D+S+L."),
            ("RQ2 — Linear vs. Nonlinear Complexity",
             "Do tree ensembles (Random Forest, Gradient Boosting) capture useful nonlinearities and interactions beyond regularized linear regression (Ridge) and a training-mean baseline?"),
            ("RQ3 — Stress_Level Overlap & Sensitivity",
             "Stress_Level is excluded from primary analysis due to target overlap. How do error patterns and feature importance change when Stress_Level is added?"),
            ("Strict Leakage Prevention",
             "Deduplicate before splitting; group-aware 80/20 locked test set (seed=42); shared 5-fold CV; all imputation, scaling, and rare-category pooling refitted inside each fold."),
        ])
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 3: Data Audit & EDA Overview
        fig, ax = new_slide("2. Data Audit & Training-Set EDA", "5,000 Kaggle records → 4,998 deduplicated; severe multicollinearity & synthetic signals", 3)
        embed_img(fig, os.path.join(FIG_DIR, "fig1_eda_overview.png"), [0.03, 0.25, 0.94, 0.58])
        ax.add_patch(plt.Rectangle((0.03, 0.06), 0.94, 0.16, facecolor=LIGHT, edgecolor="#D1D5DB"))
        ax.text(0.05, 0.175, "Audit Findings:  0 missing cells raw  |  2 exact duplicates removed  |  10 negative Physical_Activity_Hours (−0.4 to −0.1) flagged as NaN",
                color=NAVY, fontsize=11.5, fontweight="bold")
        ax.text(0.05, 0.11, "Collinearity:  Usage vs Unlocks r = 0.960 (VIF = 16.9), Usage vs Study r = −0.878, Usage vs Sleep r = −0.809  →  justifies Ridge + grouped removal.",
                color=TEXT, fontsize=11)
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 4: Preprocessing & Validation Protocol
        fig, ax = new_slide("3. Preprocessing, Splits & Controlled Tuning", "Leakage-free scikit-learn Pipelines with shared group-aware 5-fold CV", 4)
        add_bullets(ax, [
            ("Frozen Group-Aware Splits (seed = 42)",
             "5 repeated predictor profiles (10 rows) kept intact via GroupShuffleSplit (Train n = 3,998; Locked Test n = 1,000) and shuffled 5-fold GroupKFold (zero leakage verified)."),
            ("Within-Fold Preprocessing Pipeline",
             "Numeric: median imputation (+ StandardScaler for Ridge). Categorical: most-frequent imputation + OneHotEncoder(min_frequency=20, handle_unknown='infrequent_if_exist') pooling ~78 rare countries."),
            ("Controlled Hyperparameter Budgets",
             "Mean Baseline; Ridge (7 alphas: 0.01–500); Random Forest (24 configs: depth, leaf, max_features); Gradient Boosting (18 configs: n_estimators, lr, depth). Primary metric: RMSE."),
            ("Single-Shot Test Evaluation & Uncertainty",
             "After freezing hyperparameters on CV, evaluate selected model and comparators ONCE on locked test set with B = 2,000 paired bootstrap 95% CIs for RMSE differences."),
        ])
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 5: Main Results — RQ1 & RQ2
        fig, ax = new_slide("4. Main Results: Feature Groups (RQ1) & Models (RQ2)", "Random Forest on D+S+L achieves Test RMSE = 0.3876 (R² = 0.9090), beating Ridge by −36.8%", 5)
        embed_img(fig, os.path.join(FIG_DIR, "fig3_model_and_feature_comparison.png"), [0.02, 0.22, 0.96, 0.61])
        ax.add_patch(plt.Rectangle((0.03, 0.06), 0.94, 0.14, facecolor=LIGHT, edgecolor="#D1D5DB"))
        ax.text(0.05, 0.155, "RQ1 Answer: Adding S to D+L cuts RF Test RMSE by −0.1024 [−0.1229, −0.0818] (and Ridge by −0.0440 [−0.0582, −0.0282]).",
                color=ACCENT, fontsize=11.5, fontweight="bold")
        ax.text(0.05, 0.095, "RQ2 Answer: RF beats Ridge by −0.2257 [−0.2487, −0.2026] and GB by −0.0723 [−0.0838, −0.0605] on D+S+L.",
                color=NAVY, fontsize=11.5, fontweight="bold")
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 6: Summary Table of CV & Locked Test Metrics
        fig, ax = new_slide("5. Quantitative Summary: 5-Fold CV vs. Locked Test Set", "Consistent generalization across all feature groups and model families", 6)
        rows = [
            ["D", "Mean Baseline", "1.2760 ± 0.0351", "1.2865", "1.0674", "−0.0024"],
            ["D", "Ridge / RF", "1.1802 / 1.1168", "1.2026 / 1.1360", "0.9615 / 0.8514", "0.124 / 0.218"],
            ["D+S", "Ridge / RF", "0.6607 / 0.4704", "0.6601 / 0.4094", "0.5157 / 0.2965", "0.736 / 0.899"],
            ["D+L", "Ridge / RF", "0.6567 / 0.5046", "0.6573 / 0.4900", "0.5174 / 0.3661", "0.738 / 0.855"],
            ["S+L", "Ridge / RF", "0.6834 / 0.5252", "0.6858 / 0.4987", "0.5368 / 0.3782", "0.715 / 0.849"],
            ["D+S+L", "Ridge", "0.6141 ± 0.0111", "0.6133", "0.4790", "0.7722"],
            ["D+S+L", "Gradient Boosting", "0.4607 ± 0.0093", "0.4599", "0.3497", "0.8719"],
            ["D+S+L", "Random Forest (Selected)", "0.4219 ± 0.0073", "0.3876", "0.2855", "0.9090"],
            ["D+S+L+Stress", "Ridge / RF", "0.6089 / 0.4213", "0.6052 / 0.3861", "0.4739 / 0.2846", "0.778 / 0.910"],
        ]
        cols = ["Feature Group", "Model", "5-Fold CV RMSE", "Test RMSE", "Test MAE", "Test R²"]
        tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center",
                       bbox=[0.04, 0.18, 0.92, 0.62])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(11)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#CBD5E1")
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold")
            elif r == 8:
                cell.set_facecolor("#D4EFDF")
                cell.set_text_props(fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor(LIGHT)
        ax.text(0.04, 0.10, "Selected primary model: Random Forest on D+S+L (max_depth=None, max_features=0.6, min_samples_leaf=2, n_estimators=200).",
                color=ACCENT, fontsize=11.5, fontweight="bold")
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 7: Interpretability & RQ3 (Stress_Level)
        fig, ax = new_slide("6. Interpretability & Effect of Stress_Level (RQ3)", "Usage Hours, Sleep, Country, and Unlocks dominate; Stress_Level adds zero gain to RF", 7)
        embed_img(fig, os.path.join(FIG_DIR, "fig4_interpretability.png"), [0.02, 0.22, 0.96, 0.61])
        ax.add_patch(plt.Rectangle((0.03, 0.06), 0.94, 0.14, facecolor=LIGHT, edgecolor="#D1D5DB"))
        ax.text(0.05, 0.155, "RQ3 Finding: Adding Stress_Level yields ΔRMSE = −0.0016 [−0.0057, +0.0023] for RF (n.s.) and −0.0012 for GB (n.s.).",
                color=NAVY, fontsize=11.5, fontweight="bold")
        ax.text(0.05, 0.095, "In Ridge, Stress_Level steals importance from Usage (0.258→0.174) & Sleep (0.255→0.196), acting as a proxy for nonlinear D+S+L interactions.",
                color=TEXT, fontsize=10.8)
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 8: Residual Diagnostics & Subgroup Errors
        fig, ax = new_slide("7. Residual Diagnostics & Subgroup Error Analysis", "Well-calibrated residuals; consistent accuracy across academic levels and gender", 8)
        embed_img(fig, os.path.join(FIG_DIR, "fig5_residuals_and_subgroups.png"), [0.02, 0.23, 0.96, 0.60])
        ax.add_patch(plt.Rectangle((0.03, 0.06), 0.94, 0.14, facecolor=LIGHT, edgecolor="#D1D5DB"))
        ax.text(0.05, 0.155, "Residuals (RF D+S+L): 82.6% of test predictions within ±0.5 pts; 98.4% within ±1.0 pt; near-zero bias.",
                color=NAVY, fontsize=11.5, fontweight="bold")
        ax.text(0.05, 0.095, "Subgroups: Uniform RMSE across Undergrad (0.385), High School (0.390), Graduate (0.395); Female (0.362) slightly lower than Male (0.409).",
                color=TEXT, fontsize=10.8)
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 9: Sensitivity Analysis & Synthetic Data Verification
        fig, ax = new_slide("8. Sensitivity Checks & Synthetic Data Audit", "Conclusions are invariant to invalid-value handling; data shows clear synthetic signatures", 9)
        add_bullets(ax, [
            ("Sensitivity to 10 Negative Physical_Activity_Hours Values",
             "Across 4 strategies (Median Impute in fold, Clip to 0.0, Drop 10 rows, Keep raw), Ridge Test RMSE stays 0.6133–0.6134 and RF Test RMSE stays 0.3832–0.3876 (all R² = 0.909–0.911)."),
            ("Leakage & Target-Construction Check",
             "Test R² = 0.909 is high but not near-perfect (0.99+), ruling out direct target leakage. However, four signatures confirm synthetic educational generation:"),
            ("Evidence of Synthetic Generation",
             "(1) Usage–Unlocks r = 0.960; (2) Unclipped Gaussian negative tail in Physical_Activity_Hours (−0.4); (3) Extreme country/platform offsets (Japan +1.18, Pakistan −1.30, VKontakte +0.93); (4) No documented sampling protocol or clinical instrument."),
            ("Limits of Interpretation",
             "No clinical thresholding, no causal claims, and no generalization beyond this dataset's generated patterns and modelling methodology."),
        ], dy=0.08)
        pdf.savefig(fig)
        plt.close(fig)

        # Slide 10: Conclusions & Team Contributions
        fig, ax = new_slide("9. Conclusions & Team Contributions", "Reproducible end-to-end study delivered in Python, Colab, and Google Drive (5001-work)", 10)
        add_bullets(ax, [
            ("Key Takeaways",
             "Social media variables add strong incremental predictive power beyond demographics & lifestyle (RQ1); nonlinear tree ensembles beat Ridge by 37% RMSE (RQ2); Stress_Level is redundant once nonlinear D+S+L patterns are captured (RQ3)."),
            ("Yuchao CHEN (61042404)",
             "Provenance checks, data dictionary, duplicate & anomaly audit, and preprocessing pipeline design."),
            ("Zichong WANG (60728510)",
             "Training-only EDA, multicollinearity diagnostics, Ridge regression, and feature-group comparisons."),
            ("Tianhao Wu (60976749)",
             "Random Forest & Gradient Boosting pipelines, controlled tuning budgets, and Colab/script reproducibility."),
            ("Kairan Zhang (61077430)",
             "Locked test evaluation, paired bootstrap CIs, residual/subgroup error analysis, and sensitivity checks."),
        ], y_start=0.80, fontsize=12.5)
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Generated 10-page presentation PDF: {pdf_path}")


def build_appendix_pdf():
    """Create the PDF Appendix containing contributions, data dictionary, cleaning log, and code summary."""
    pdf_path = os.path.join(RES_DIR, "Team_MindScope_Appendix.pdf")
    dd = pd.read_csv(os.path.join(RES_DIR, "audit", "data_dictionary.csv"))
    sens = pd.read_csv(os.path.join(RES_DIR, "evaluation", "sensitivity_negative_pa.csv"))
    boot = pd.read_csv(os.path.join(RES_DIR, "evaluation", "paired_bootstrap_ci.csv"))

    NAVY = "#1B365D"
    with PdfPages(pdf_path) as pdf:
        # Page 1: Team Contributions & Reproducibility Overview
        fig = plt.figure(figsize=(8.5, 11))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.06, 0.94, "DSC5001 Project Appendix — Team MindScope", fontsize=18, fontweight="bold", color=NAVY)
        ax.text(0.06, 0.91, "Predicting Student Mental Health Scores: Contributions, Audit Log & Source Code", fontsize=11, color="#4B5563")
        ax.plot([0.06, 0.94], [0.895, 0.895], color=NAVY, lw=1.5)

        body = (
            "1. TEAM CONTRIBUTIONS LOG\n"
            "  • Yuchao CHEN (61042404): Dataset provenance & SHA-256 verification, data dictionary,\n"
            "    duplicate/anomaly audit (2 exact duplicates, 10 negative Physical_Activity_Hours),\n"
            "    and leakage-free scikit-learn ColumnTransformer preprocessing design.\n"
            "  • Zichong WANG (60728510): Training-set-only EDA, correlation & VIF collinearity\n"
            "    diagnostics, Ridge regression benchmarking, and D / D+S / D+L / D+S+L comparisons.\n"
            "  • Tianhao Wu (60976749): Random Forest and Gradient Boosting pipelines, controlled\n"
            "    hyperparameter search grids, Colab notebook packaging, and clean-run verification.\n"
            "  • Kairan Zhang (61077430): Locked 20% test evaluation (run once), paired bootstrap\n"
            "    95% CIs (B=2,000), residual & subgroup error analysis, and sensitivity analyses.\n"
            "  • All four members peer-reviewed code, contributed to interpretation, and presented.\n\n"
            "2. DATA CLEANING & SPLIT LOG\n"
            "  • Raw dataset: 5,000 rows x 13 columns, 0 missing cells (Kaggle CC BY 4.0).\n"
            "  • Exact duplicates removed before splitting: 2 rows (indices 2405, 2463) -> 4,998 rows.\n"
            "  • Missing outcomes: 0 rows (rule: exclude if present).\n"
            "  • Invalid Physical_Activity_Hours (< 0): 10 rows (-0.4 to -0.1; 9 train, 1 test)\n"
            "    flagged as NaN and median-imputed strictly within training folds.\n"
            "  • Repeated predictor profiles: 5 profiles (10 rows) grouped via GroupShuffleSplit\n"
            "    (80/20, seed=42 -> 3,998 train / 1,000 test) and shuffled 5-fold GroupKFold.\n"
            "  • Rare categories: OneHotEncoder(min_frequency=20, handle_unknown='infrequent_if_exist').\n\n"
            "3. REPOSITORY & GOOGLE DRIVE ARTIFACTS (5001-work)\n"
            "  • Notebook (Colab): DSC5001_Mental_Health_Colab.ipynb\n"
            "  • Scripts: src/01_data_audit.py through src/05_generate_artifacts.py\n"
            "  • Saved Models: models/*.joblib (fitted on full 80% training split)\n"
            "  • Tables & Figures: results/audit, results/splits, results/cv, results/evaluation, results/figures"
        )
        ax.text(0.06, 0.87, body, fontsize=9.5, va="top", family="monospace", linespacing=1.45, color="#1F2937")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Data Dictionary & Sensitivity Table
        fig = plt.figure(figsize=(8.5, 11))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.06, 0.94, "4. Data Dictionary (Deduplicated n = 4,998)", fontsize=14, fontweight="bold", color=NAVY)
        dd_rows = []
        for _, r in dd.iterrows():
            val_str = str(r["range_or_categories"])
            if len(val_str) > 48:
                val_str = val_str[:45] + "..."
            dd_rows.append([r["column"], r["dtype"], str(r["nunique_dedup"]), val_str])
        tbl1 = ax.table(cellText=dd_rows, colLabels=["Column", "Dtype", "Unique", "Range / Categories"],
                        loc="center", cellLoc="left", bbox=[0.05, 0.50, 0.90, 0.41])
        tbl1.auto_set_font_size(False)
        tbl1.set_fontsize(8.2)
        for (r, c), cell in tbl1.get_celld().items():
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold")

        ax.text(0.06, 0.45, "5. Sensitivity Analysis: 10 Negative Physical_Activity_Hours Values", fontsize=14, fontweight="bold", color=NAVY)
        s_rows = [
            [r["strategy"], r["model"].replace("_", " "), f"{r['cv_rmse_mean']:.4f}±{r['cv_rmse_sd']:.4f}",
             f"{r['test_rmse']:.4f}", f"{r['test_r2']:.4f}"]
            for _, r in sens.iterrows()
        ]
        tbl2 = ax.table(cellText=s_rows, colLabels=["Strategy", "Model", "CV RMSE", "Test RMSE", "Test R²"],
                        loc="center", cellLoc="center", bbox=[0.05, 0.14, 0.90, 0.28])
        tbl2.auto_set_font_size(False)
        tbl2.set_fontsize(8.3)
        for (r, c), cell in tbl2.get_celld().items():
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: Complete Paired Bootstrap CI Table & Core Pipeline Code Excerpt
        fig = plt.figure(figsize=(8.5, 11))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.06, 0.94, "6. Complete Paired Bootstrap 95% CIs (B = 2,000, Locked Test Set)", fontsize=13.5, fontweight="bold", color=NAVY)
        b_rows = [
            [r["comparison"][:46], f"{r['diff_a_minus_b']:+.4f}", f"[{r['ci_95_low']:+.4f}, {r['ci_95_high']:+.4f}]",
             "Yes" if r["excludes_zero"] else "No"]
            for _, r in boot.iterrows()
        ]
        tbl3 = ax.table(cellText=b_rows, colLabels=["Comparison (A − B)", "ΔRMSE", "95% CI", "Excl. 0"],
                        loc="center", cellLoc="left", bbox=[0.05, 0.46, 0.90, 0.45])
        tbl3.auto_set_font_size(False)
        tbl3.set_fontsize(8.0)
        for (r, c), cell in tbl3.get_celld().items():
            if r == 0:
                cell.set_facecolor(NAVY)
                cell.set_text_props(color="white", fontweight="bold")

        ax.text(0.06, 0.41, "7. Core Leakage-Free Pipeline Definition (src/03_train_and_cv.py)", fontsize=13, fontweight="bold", color=NAVY)
        code_snippet = (
            "def build_pipeline(cols, model_name):\n"
            "    num_cols = [c for c in cols if c in NUMERIC_ALL]\n"
            "    cat_cols = [c for c in cols if c not in NUMERIC_ALL]\n"
            "    num_steps = [('imputer', SimpleImputer(strategy='median'))]\n"
            "    if model_name == 'Ridge': num_steps.append(('scaler', StandardScaler()))\n"
            "    cat_pipe = Pipeline([\n"
            "        ('imputer', SimpleImputer(strategy='most_frequent')),\n"
            "        ('ohe', OneHotEncoder(min_frequency=20,\n"
            "                              handle_unknown='infrequent_if_exist', sparse_output=False)),\n"
            "    ])\n"
            "    prep = ColumnTransformer([('num', Pipeline(num_steps), num_cols),\n"
            "                              ('cat', cat_pipe, cat_cols)], remainder='drop')\n"
            "    return Pipeline([('prep', prep), ('model', estimator)])"
        )
        ax.text(0.06, 0.38, code_snippet, fontsize=8.3, va="top", family="monospace", linespacing=1.38, color="#111827")
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Generated PDF appendix: {pdf_path}")


def main():
    make_figures()
    write_markdown_report()
    build_slides_pdf()
    build_appendix_pdf()


if __name__ == "__main__":
    main()
