# Predicting Student Mental Health Scores: Social Media Use and Lifestyle Factors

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

- **Source:** Kaggle (`shivasingh4945/student-social-media-and-mental-health-impact`), SHA-256: `32b542a497c39389...`
- **Raw Dimensions:** 5000 rows × 13 columns; **0 empty cells** in raw CSV.
- **Target Variable:** `Mental_Health_Score`, continuous in `[3.6, 9.4]` (mean = 6.23, SD = 1.28).
- **Exact Duplicates:** 2 exact duplicate rows (indices 2405 and 2463) removed **before** splitting → **4998 records**.
- **Invalid Values:** 10 negative `Physical_Activity_Hours` values (range −0.4 to −0.1; 9 in train, 1 in test) flagged as `NaN` and median-imputed strictly inside each training fold.
- **Repeated Predictor Profiles:** 5 predictor profiles appear twice (10 rows total). All splitting (`GroupShuffleSplit`, 80/20, `seed=42`) and 5-fold CV (`GroupKFold`, `shuffle=True, random_state=42`) kept repeated profiles together (**verified zero group leakage**).
- **Rare Categories:** `Country` has 111 unique values, ~78 with counts ≤ 8. Inside every `scikit-learn` `Pipeline`, `OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist")` pools rare categories using training-fold frequencies and explicitly handles unseen categories.

---

## 3. Cross-Validation & Locked Test Set Performance

All preprocessing steps (median imputation, StandardScaler for Ridge, most-frequent imputation, and rare-category-pooled OHE) were refitted inside every CV fold.

| Feature Group | Model | 5-Fold CV RMSE (Mean ± SD) | 5-Fold CV $R^2$ | Locked Test RMSE | Locked Test MAE | Locked Test $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| D | Mean Baseline | 1.2760 ± 0.0351 | -0.0002 | 1.2865 | 1.0674 | -0.0024 |
| D | Ridge | 1.1802 ± 0.0226 | 0.1437 | 1.2026 | 0.9615 | 0.1240 |
| D | Random Forest | 1.1168 ± 0.0173 | 0.2333 | 1.1360 | 0.8514 | 0.2183 |
| D | Gradient Boosting | 1.1136 ± 0.0168 | 0.2376 | 1.1301 | 0.8487 | 0.2264 |
| D+S | Mean Baseline | 1.2760 ± 0.0351 | -0.0002 | 1.2865 | 1.0674 | -0.0024 |
| D+S | Ridge | 0.6607 ± 0.0159 | 0.7316 | 0.6601 | 0.5157 | 0.7361 |
| D+S | Random Forest | 0.4704 ± 0.0194 | 0.8635 | 0.4094 | 0.2965 | 0.8985 |
| D+S | Gradient Boosting | 0.5181 ± 0.0116 | 0.8347 | 0.4940 | 0.3752 | 0.8522 |
| D+L | Mean Baseline | 1.2760 ± 0.0351 | -0.0002 | 1.2865 | 1.0674 | -0.0024 |
| D+L | Ridge | 0.6567 ± 0.0025 | 0.7346 | 0.6573 | 0.5174 | 0.7383 |
| D+L | Random Forest | 0.5046 ± 0.0122 | 0.8432 | 0.4900 | 0.3661 | 0.8546 |
| D+L | Gradient Boosting | 0.5200 ± 0.0036 | 0.8336 | 0.5255 | 0.4024 | 0.8327 |
| S+L | Mean Baseline | 1.2760 ± 0.0351 | -0.0002 | 1.2865 | 1.0674 | -0.0024 |
| S+L | Ridge | 0.6834 ± 0.0167 | 0.7128 | 0.6858 | 0.5368 | 0.7151 |
| S+L | Random Forest | 0.5252 ± 0.0163 | 0.8304 | 0.4987 | 0.3782 | 0.8494 |
| S+L | Gradient Boosting | 0.5537 ± 0.0165 | 0.8114 | 0.5603 | 0.4389 | 0.8098 |
| D+S+L | Mean Baseline | 1.2760 ± 0.0351 | -0.0002 | 1.2865 | 1.0674 | -0.0024 |
| D+S+L | Ridge | 0.6141 ± 0.0111 | 0.7682 | 0.6133 | 0.4790 | 0.7722 |
| D+S+L | Random Forest | 0.4219 ± 0.0073 | 0.8905 | 0.3876 | 0.2855 | 0.9090 |
| D+S+L | Gradient Boosting | 0.4607 ± 0.0093 | 0.8694 | 0.4599 | 0.3497 | 0.8719 |
| D+S+L+Stress | Mean Baseline | 1.2760 ± 0.0351 | -0.0002 | 1.2865 | 1.0674 | -0.0024 |
| D+S+L+Stress | Ridge | 0.6089 ± 0.0097 | 0.7720 | 0.6052 | 0.4739 | 0.7781 |
| D+S+L+Stress | Random Forest | 0.4213 ± 0.0077 | 0.8908 | 0.3861 | 0.2846 | 0.9097 |
| D+S+L+Stress | Gradient Boosting | 0.4590 ± 0.0066 | 0.8704 | 0.4587 | 0.3513 | 0.8725 |

### Paired Bootstrap 95% Confidence Intervals ($B = 2,000$, Locked Test Set)

| Comparison (A vs B) | ΔRMSE (A − B) | 95% Paired Bootstrap CI | Excludes 0? |
| :--- | :---: | :---: | :---: |
| RQ1: RF (D+S+L) vs RF (D+L) [Add S to D+L] | -0.1024 | [-0.1229, -0.0818] | Yes |
| RQ1: Ridge (D+S+L) vs Ridge (D+L) [Add S to D+L] | -0.0440 | [-0.0582, -0.0282] | Yes |
| RQ1: RF (D+S) vs RF (D) [Add S to D] | -0.7266 | [-0.7741, -0.6799] | Yes |
| RQ1: RF (D+L) vs RF (D) [Add L to D] | -0.6460 | [-0.6961, -0.5951] | Yes |
| RQ1: RF (D+S+L) vs RF (D+S) [Add L to D+S] | -0.0218 | [-0.0409, -0.0024] | Yes |
| RQ1: RF (D+S+L) vs RF (S+L) [Add D to S+L] | -0.1111 | [-0.1287, -0.0940] | Yes |
| RQ2: RF vs Ridge on D+S+L | -0.2257 | [-0.2487, -0.2026] | Yes |
| RQ2: GB vs Ridge on D+S+L | -0.1534 | [-0.1748, -0.1326] | Yes |
| RQ2: RF vs GB on D+S+L | -0.0723 | [-0.0838, -0.0605] | Yes |
| Baseline: RF (D+S+L) vs Mean Baseline | -0.8989 | [-0.9421, -0.8532] | Yes |
| Baseline: Ridge (D+S+L) vs Mean Baseline | -0.6732 | [-0.7135, -0.6323] | Yes |
| RQ3: RF (D+S+L+Stress) vs RF (D+S+L) | -0.0016 | [-0.0057, +0.0023] | No |
| RQ3: GB (D+S+L+Stress) vs GB (D+S+L) | -0.0012 | [-0.0072, +0.0048] | No |
| RQ3: Ridge (D+S+L+Stress) vs Ridge (D+S+L) | -0.0080 | [-0.0130, -0.0028] | Yes |

---

## 4. Interpretability, Residual Diagnostics & Subgroup Errors

- **Validation Permutation Importance (Random Forest, `D+S+L`):** The dominant predictors are `Avg_Daily_Usage_Hours` (ΔRMSE = +0.551 ± 0.012), `Sleep_Hours_Per_Night` (+0.351 ± 0.020), `Country` (+0.187 ± 0.015), and `Daily_Unlocks` (+0.121 ± 0.013). Because `Avg_Daily_Usage_Hours` correlates strongly with `Daily_Unlocks` ($r=0.960$), `Study_Hours` ($r=-0.878$), and `Sleep_Hours_Per_Night` ($r=-0.809$), grouped feature removal confirms that each domain (`D`, `S`, and `L`) adds statistically significant incremental value.
- **Effect of Adding `Stress_Level` (RQ3):** In Ridge, adding `Stress_Level` reduces permutation importance of `Avg_Daily_Usage_Hours` (`0.258 → 0.174`) and `Sleep_Hours_Per_Night` (`0.255 → 0.196`) while assigning `+0.056` to `Stress_Level`. In Random Forest, `Stress_Level` receives minimal importance (`+0.014`) and does not reduce test RMSE, confirming it is largely redundant with nonlinear interactions of `D+S+L`.
- **Residual Diagnostics (RF `D+S+L` on Test Set):** Residual mean = `+0.0398`, SD = `0.3857`, IQR = `0.4147`, with **81.9%** of test predictions within ±0.5 score points and **97.7%** within ±1.0 point.

### Subgroup Error Analysis (Selected Model: Random Forest `D+S+L`)

| Subgroup Variable | Subgroup | Test n | RMSE | MAE | Mean Bias (Pred − True) | $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Academic_Level | Graduate | 196 | 0.3947 | 0.2963 | -0.0595 | 0.9240 |
| Academic_Level | High School | 98 | 0.3903 | 0.3060 | +0.0319 | 0.9262 |
| Academic_Level | Undergraduate | 706 | 0.3852 | 0.2796 | -0.0444 | 0.8982 |
| Gender | Female | 462 | 0.3617 | 0.2692 | -0.0252 | 0.9207 |
| Gender | Male | 538 | 0.4086 | 0.2994 | -0.0524 | 0.8986 |
| Stress_Level | High | 278 | 0.3426 | 0.2502 | -0.0508 | 0.8277 |
| Stress_Level | Low | 131 | 0.4452 | 0.3356 | -0.0710 | 0.6257 |
| Stress_Level | Medium | 257 | 0.3745 | 0.2722 | -0.0300 | 0.8147 |
| Stress_Level | Very High | 334 | 0.4080 | 0.3054 | -0.0261 | 0.5855 |

---

## 5. Sensitivity Analysis: Handling 10 Negative `Physical_Activity_Hours` Values

| Cleaning Strategy (10 Negative PA Rows) | Model | Train / Test n | 5-Fold CV RMSE | Locked Test RMSE | Locked Test $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Primary: Flag NaN + Median Impute | Ridge | 3998 / 1000 | 0.6141 ± 0.0111 | 0.6133 | 0.7722 |
| Primary: Flag NaN + Median Impute | Random Forest | 3998 / 1000 | 0.4219 ± 0.0073 | 0.3876 | 0.9090 |
| Alt A: Clip negative to 0.0 | Ridge | 3998 / 1000 | 0.6140 ± 0.0110 | 0.6134 | 0.7721 |
| Alt A: Clip negative to 0.0 | Random Forest | 3998 / 1000 | 0.4216 ± 0.0060 | 0.3859 | 0.9098 |
| Alt B: Drop negative rows | Ridge | 3989 / 999 | 0.6143 ± 0.0111 | 0.6134 | 0.7723 |
| Alt B: Drop negative rows | Random Forest | 3989 / 999 | 0.4222 ± 0.0074 | 0.3832 | 0.9111 |
| Alt C: Keep raw negative values | Ridge | 3998 / 1000 | 0.6140 ± 0.0110 | 0.6134 | 0.7721 |
| Alt C: Keep raw negative values | Random Forest | 3998 / 1000 | 0.4215 ± 0.0072 | 0.3864 | 0.9096 |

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
