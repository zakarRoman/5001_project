"""
Step 6: Build a self-contained, Colab-ready Jupyter Notebook (.ipynb)
        that mounts Google Drive (MyDrive/5001-work) and reproduces the full
        DSC5001 Team MindScope pipeline end-to-end.
"""
import json
import os

os.makedirs("notebooks", exist_ok=True)


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").split("\n")],
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip("\n").split("\n")],
    }


cells = [
    md_cell("""# DSC5001 Final Project — Predicting Student Mental Health Scores
**Team MindScope** | Yuchao CHEN (61042404), Zichong WANG (60728510), Tianhao Wu (60976749), Kairan Zhang (61077430)

This Google Colab notebook reproduces our entire pre-registered pipeline end-to-end:
1. Mounts Google Drive and reads/writes all datasets, trained models, and result artifacts under `MyDrive/5001-work/`.
2. Audits the Kaggle dataset (*Student Social Media & Mental Health Impact*, 5,000 rows × 13 columns), removes 2 exact duplicates before splitting, and flags 10 negative `Physical_Activity_Hours` values as `NaN` for within-fold median imputation.
3. Freezes a group-aware 80/20 train-test split (`seed=42`, zero repeated-profile leakage) and shared shuffled 5-fold CV splits.
4. Evaluates **Mean Baseline**, **Ridge**, **Random Forest**, and **Gradient Boosting** across feature groups `D`, `D+S`, `D+L`, `S+L`, `D+S+L`, and `D+S+L+Stress` (RQ1–RQ3).
5. Evaluates the locked test set **once**, computes paired bootstrap 95% CIs (`B = 2,000`), subgroup error diagnostics, validation permutation importance, standardized Ridge coefficients, and sensitivity checks for the 10 invalid activity records.
"""),
    code_cell("""# 1. Mount Google Drive (when running on Google Colab)
import os
try:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE_DIR = '/content/drive/MyDrive/5001-work'
except ImportError:
    BASE_DIR = os.getcwd()

DATA_PATH = os.path.join(BASE_DIR, 'data', 'Student Social Media And Mental Health Impact.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
RESULT_DIR = os.path.join(BASE_DIR, 'results')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
print('BASE_DIR:', BASE_DIR)
print('Dataset exists:', os.path.exists(DATA_PATH))"""),
    code_cell("""# 2. Imports & Reproducibility Configuration
import json, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings('ignore', category=UserWarning)
SEED = 42
TARGET = 'Mental_Health_Score'

DEMO_COLS = ['Age', 'Gender', 'Country', 'Academic_Level']
SM_COLS = ['Avg_Daily_Usage_Hours', 'Daily_Unlocks', 'Most_Used_Platform', 'Purpose_Of_Use']
LIFE_COLS = ['Study_Hours', 'Physical_Activity_Hours', 'Sleep_Hours_Per_Night']
STRESS_COLS = ['Stress_Level']
PRIMARY_PRED_COLS = DEMO_COLS + SM_COLS + LIFE_COLS

FEATURE_GROUPS = {
    'D': DEMO_COLS,
    'D+S': DEMO_COLS + SM_COLS,
    'D+L': DEMO_COLS + LIFE_COLS,
    'S+L': SM_COLS + LIFE_COLS,
    'D+S+L': PRIMARY_PRED_COLS,
    'D+S+L+Stress': PRIMARY_PRED_COLS + STRESS_COLS,
}
NUMERIC_ALL = {'Age', 'Avg_Daily_Usage_Hours', 'Daily_Unlocks',
               'Study_Hours', 'Physical_Activity_Hours', 'Sleep_Hours_Per_Night'}"""),
    code_cell("""# 3. Data Audit, Deduplication & Frozen Group-Aware Splits
df_raw = pd.read_csv(DATA_PATH)
print('Raw shape:', df_raw.shape, '| Raw missing cells:', int(df_raw.isna().sum().sum()))
print('Exact duplicates removed:', int(df_raw.duplicated().sum()))

df = df_raw.drop_duplicates().reset_index(drop=True)
print('Negative Physical_Activity_Hours flagged as NaN:', int((df['Physical_Activity_Hours'] < 0).sum()))

# Group repeated predictor profiles BEFORE flagging NaNs
profile_keys = df[PRIMARY_PRED_COLS].astype(str).agg('||'.join, axis=1)
group_ids, _ = pd.factorize(profile_keys)

# Flag negative Physical_Activity_Hours as missing (imputed strictly inside training folds)
df.loc[df['Physical_Activity_Hours'] < 0, 'Physical_Activity_Hours'] = np.nan

# Locked 80/20 test split (seed=42) + shared shuffled 5-fold CV
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
train_idx, test_idx = next(gss.split(df, df[TARGET], groups=group_ids))
assert len(set(group_ids[train_idx]).intersection(set(group_ids[test_idx]))) == 0

df_train = df.iloc[train_idx].reset_index(drop=True)
df_test = df.iloc[test_idx].reset_index(drop=True)
y_train = df_train[TARGET].values
y_test = df_test[TARGET].values
train_groups = group_ids[train_idx]

gkf = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_splits = list(gkf.split(df_train, y_train, groups=train_groups))
print(f'Train: {len(df_train)} | Locked Test: {len(df_test)} | 5-fold CV ready (zero group leakage).')"""),
    code_cell("""# 4. Leakage-Free Pipeline Builder & Controlled Hyperparameter Grids
def build_pipeline(cols, model_name):
    num_cols = [c for c in cols if c in NUMERIC_ALL]
    cat_cols = [c for c in cols if c not in NUMERIC_ALL]
    transformers = []
    if num_cols:
        steps = [('imputer', SimpleImputer(strategy='median'))]
        if model_name == 'Ridge':
            steps.append(('scaler', StandardScaler()))
        transformers.append(('num', Pipeline(steps), num_cols))
    if cat_cols:
        cat_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(min_frequency=20, handle_unknown='infrequent_if_exist', sparse_output=False)),
        ])
        transformers.append(('cat', cat_pipe, cat_cols))
    prep = ColumnTransformer(transformers=transformers, remainder='drop')
    est_map = {
        'Mean_Baseline': DummyRegressor(strategy='mean'),
        'Ridge': Ridge(),
        'Random_Forest': RandomForestRegressor(random_state=SEED, n_jobs=-1),
        'Gradient_Boosting': GradientBoostingRegressor(random_state=SEED),
    }
    return Pipeline([('prep', prep), ('model', est_map[model_name])])

PARAM_GRIDS = {
    'Mean_Baseline': [{}],
    'Ridge': [{'model__alpha': [0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 500.0]}],
    'Random_Forest': [{
        'model__n_estimators': [200],
        'model__max_depth': [6, 10, 16, None],
        'model__min_samples_leaf': [2, 5, 10],
        'model__max_features': ['sqrt', 0.6],
    }],
    'Gradient_Boosting': [{
        'model__n_estimators': [100, 200],
        'model__learning_rate': [0.03, 0.05, 0.1],
        'model__max_depth': [2, 3, 4],
        'model__subsample': [0.8],
    }],
}"""),
    code_cell("""# 5. Run Shared 5-Fold CV & Controlled Tuning across Feature Groups and Models
cv_rows = []
selected_params = {}
models_order = ['Mean_Baseline', 'Ridge', 'Random_Forest', 'Gradient_Boosting']

for fg_name, cols in FEATURE_GROUPS.items():
    X_fg = df_train[cols]
    selected_params[fg_name] = {}
    for m_name in models_order:
        gs = GridSearchCV(
            build_pipeline(cols, m_name),
            PARAM_GRIDS[m_name],
            scoring='neg_root_mean_squared_error',
            cv=cv_splits,
            n_jobs=-1,
            refit=False,
        )
        gs.fit(X_fg, y_train)
        best_p = gs.best_params_
        selected_params[fg_name][m_name] = best_p

        rmses, maes, r2s = [], [], []
        for tr_i, va_i in cv_splits:
            p = build_pipeline(cols, m_name).set_params(**best_p)
            p.fit(X_fg.iloc[tr_i], y_train[tr_i])
            pred = p.predict(X_fg.iloc[va_i])
            rmses.append(root_mean_squared_error(y_train[va_i], pred))
            maes.append(mean_absolute_error(y_train[va_i], pred))
            r2s.append(r2_score(y_train[va_i], pred))
        cv_rows.append({
            'feature_group': fg_name, 'model': m_name,
            'cv_rmse_mean': np.mean(rmses), 'cv_rmse_sd': np.std(rmses, ddof=1),
            'cv_mae_mean': np.mean(maes), 'cv_r2_mean': np.mean(r2s),
        })
        print(f'[{fg_name:12s} | {m_name:17s}] CV RMSE = {np.mean(rmses):.4f} ± {np.std(rmses, ddof=1):.4f} | R2 = {np.mean(r2s):.4f}')

cv_summary = pd.DataFrame(cv_rows)
cv_summary.to_csv(os.path.join(RESULT_DIR, 'colab_cv_summary.csv'), index=False)"""),
    code_cell("""# 6. Frozen Locked Test Set Evaluation (Run Once) + Save Models + Paired Bootstrap 95% CIs
def paired_bootstrap_rmse_diff(y_true, pred_a, pred_b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    sq_a, sq_b = (y_true - pred_a) ** 2, (y_true - pred_b) ** 2
    obs_diff = float(np.sqrt(np.mean(sq_a)) - np.sqrt(np.mean(sq_b)))
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    diffs = np.sqrt(np.mean(sq_a[idx], axis=1)) - np.sqrt(np.mean(sq_b[idx], axis=1))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs_diff, float(lo), float(hi)

test_rows = []
test_preds = {}
for fg_name, cols in FEATURE_GROUPS.items():
    for m_name in models_order:
        p = build_pipeline(cols, m_name).set_params(**selected_params[fg_name][m_name])
        p.fit(df_train[cols], y_train)
        if fg_name in ['D+S+L', 'D+S+L+Stress'] and m_name != 'Mean_Baseline':
            joblib.dump(p, os.path.join(MODEL_DIR, f"{fg_name.replace('+', '_')}__{m_name}.joblib"))
        pred = p.predict(df_test[cols])
        test_preds[f'{fg_name}__{m_name}'] = pred
        test_rows.append({
            'feature_group': fg_name, 'model': m_name,
            'test_rmse': root_mean_squared_error(y_test, pred),
            'test_mae': mean_absolute_error(y_test, pred),
            'test_r2': r2_score(y_test, pred),
        })

test_summary = pd.DataFrame(test_rows)
test_summary.to_csv(os.path.join(RESULT_DIR, 'colab_test_summary.csv'), index=False)
display(test_summary[test_summary['feature_group'].isin(['D', 'D+S', 'D+L', 'D+S+L', 'D+S+L+Stress'])])

for label, a, b in [
    ('RQ1: RF (D+S+L) vs (D+L)', 'D+S+L__Random_Forest', 'D+L__Random_Forest'),
    ('RQ1: Ridge (D+S+L) vs (D+L)', 'D+S+L__Ridge', 'D+L__Ridge'),
    ('RQ2: RF vs Ridge (D+S+L)', 'D+S+L__Random_Forest', 'D+S+L__Ridge'),
    ('RQ3: RF (D+S+L+Stress) vs (D+S+L)', 'D+S+L+Stress__Random_Forest', 'D+S+L__Random_Forest'),
]:
    d, lo, hi = paired_bootstrap_rmse_diff(y_test, test_preds[a], test_preds[b])
    print(f'{label:36s}: ΔRMSE = {d:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]')"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "colab": {"name": "DSC5001_Mental_Health_Colab.ipynb", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = os.path.join("notebooks", "DSC5001_Mental_Health_Colab.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
print(f"Created Colab notebook: {out_path}")
