# DSC5001 课程项目：基于社交媒体使用与生活方式的学生心理健康评分预测

**团队名称**：Team MindScope  
**成员与学号**：Yuchao CHEN (61042404) · Zichong WANG (60728510) · Tianhao Wu (60976749) · Kairan Zhang (61077430)  
**数据集**：Shiva Singh, *Student Social Media & Mental Health Impact*（Kaggle，CC BY 4.0）

---

## 1. 项目简介

本项目按照 `Team-PEAKY BLINDERS-Proposal.pdf` 的预注册方案，开展一项可复现的机器学习回归研究，预测连续目标变量 **`Mental_Health_Score`**（范围 3.6–9.4）。研究围绕三个核心问题展开：

- **RQ1（社交媒体特征的增量价值）**：在已有人口统计（`D`）和生活方式（`L`）变量的基础上，加入社交媒体行为变量（`S`）能带来多少额外预测提升？（对比 `D`、`D+S`、`D+L`、`S+L`、`D+S+L`）
- **RQ2（非线性模型 vs. 线性模型）**：树集成模型（Random Forest、Gradient Boosting）能否捕捉到正则化线性回归（Ridge）和均值基线（Mean Baseline）无法表达的非线性交互模式？
- **RQ3（加入 `Stress_Level` 的敏感性分析）**：`Stress_Level` 因与目标存在测量重叠而在主分析中被排除；将其加入模型后，误差分布与特征重要性会发生怎样的变化？

### 特征分组定义

| 特征组 | 包含字段 |
| :--- | :--- |
| **D（人口统计）** | `Age`, `Gender`, `Country`, `Academic_Level` |
| **S（社交媒体）** | `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Most_Used_Platform`, `Purpose_Of_Use` |
| **L（生活方式）** | `Study_Hours`, `Physical_Activity_Hours`, `Sleep_Hours_Per_Night` |
| **Stress（敏感性）** | `Stress_Level`（仅用于 RQ3 与敏感性分析） |

---

## 2. 核心实验结果汇总

所有预处理（中位数填补、Ridge 标准化、众数填补、基于训练折频率的稀有类别合并 `OneHotEncoder(min_frequency=20)`）均封装在 `scikit-learn` `Pipeline` 中并在每一折内重新拟合。切分采用组感知 80/20 划分（`seed=42`，训练集 3,998 / 锁定测试集 1,000，零重复特征组合泄露）与共享 5 折交叉验证，测试集仅在分析冻结后评估一次。

| 特征组 | 模型 | 5 折 CV RMSE (均值 ± 标准差) | 锁定测试集 RMSE | 锁定测试集 MAE | 锁定测试集 $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `D` | Mean Baseline | `1.2760 ± 0.0351` | `1.2865` | `1.0674` | `-0.0024` |
| `D` | Ridge | `1.1802 ± 0.0226` | `1.2026` | `0.9615` | `0.1240` |
| `D` | Random Forest | `1.1168 ± 0.0173` | `1.1360` | `0.8514` | `0.2183` |
| `D+S` | Ridge / RF | `0.6607` / `0.4704` | `0.6601` / `0.4094` | `0.5157` / `0.2965` | `0.7361` / `0.8985` |
| `D+L` | Ridge / RF | `0.6567` / `0.5046` | `0.6573` / `0.4900` | `0.5174` / `0.3661` | `0.7383` / `0.8546` |
| `S+L` | Ridge / RF | `0.6834` / `0.5252` | `0.6858` / `0.4987` | `0.5368` / `0.3782` | `0.7151` / `0.8494` |
| `D+S+L` | Ridge | `0.6141 ± 0.0111` | `0.6133` | `0.4790` | `0.7722` |
| `D+S+L` | Gradient Boosting | `0.4607 ± 0.0093` | `0.4599` | `0.3497` | `0.8719` |
| **`D+S+L`** | **Random Forest（主选模型）** | **`0.4219 ± 0.0073`** | **`0.3876`** | **`0.2855`** | **`0.9090`** |
| `D+S+L+Stress` | Ridge / RF | `0.6089` / `0.4213` | `0.6052` / `0.3861` | `0.4739` / `0.2846` | `0.7781` / `0.9097` |

### 主要结论

1. **RQ1**：社交媒体特征 `S` 在 `D+L` 基础上带来显著增量收益——Random Forest 测试集 RMSE 降低 **−0.1024**（95% 配对 Bootstrap CI `[−0.1229, −0.0818]`），Ridge 降低 **−0.0440**（95% CI `[−0.0582, −0.0282]`）。
2. **RQ2**：非线性树集成显著优于线性回归——在 `D+S+L` 上 Random Forest 比 Ridge 的 RMSE 低 **−0.2257**（−36.8%，95% CI `[−0.2487, −0.2026]`），比 Gradient Boosting 低 **−0.0723**。
3. **RQ3**：加入 `Stress_Level` 对 Random Forest（ΔRMSE = `−0.0016`，95% CI 包含 0）与 Gradient Boosting（ΔRMSE = `−0.0012`，CI 包含 0）均无统计显著增益，说明其预测信息基本已被 `D+S+L` 的非线性组合覆盖；对 Ridge 仅有微小提升（`−0.0080`），并会将重要性从使用时长和睡眠时长分流至压力等级。
4. **稳健性与数据边界**：针对 10 条负值 `Physical_Activity_Hours` 的 4 种清洗策略（折内中位数填补 / 截断为 0 / 删除 10 行 / 保留原值）结果高度一致（RMSE 差异 `< 0.0045`）。此外，高共线性（`Avg_Daily_Usage_Hours` 与 `Daily_Unlocks` $r=0.960$，VIF = 16.9）、负值活动时长尾分布及显著的国家/平台偏移表明该教育数据集具有明显的**合成生成特征**，所有结论仅限于数据生成模式与建模方法本身，不作因果推断或临床诊断外推。

---

## 3. 项目目录结构

```text
5001_porject/
├── README.md                                  # 本中文说明文档
├── Team-PEAKY BLINDERS-Proposal.pdf           # 原始项目开题报告（只读）
├── data/
│   └── raw/
│       └── Student Social Media And Mental Health Impact.csv  # Kaggle 原始数据（只读保留）
├── src/
│   ├── 01_data_audit.py                       # 数据溯源、SHA-256 校验、重复/异常审计与数据字典
│   ├── 02_eda_and_splits.py                   # 去重、组感知 80/20 切分、共享 5 折划分与训练集 EDA
│   ├── 03_train_and_cv.py                     # 5 折交叉验证、受控超参搜索、排列重要性与 Ridge 系数
│   ├── 04_final_evaluation.py                 # 锁定测试集单次评估、配对 Bootstrap CI、亚组误差与敏感性分析
│   ├── 05_generate_artifacts.py               # 生成论文级图表、最终报告、10 页 PPT PDF 与附录 PDF
│   └── 06_build_colab_notebook.py             # 自动构建 Colab Notebook
├── models/                                    # 完整 80% 训练集拟合的模型流水线（.joblib）
└── results/
    ├── DSC5001_Final_Report.md                # 完整英文项目分析报告
    ├── Team_MindScope_Presentation_Slides.pdf # 最终展示幻灯片（10 页）
    ├── Team_MindScope_Appendix.pdf            # 项目附录（成员贡献、数据字典、清洗日志、核心代码）
    ├── audit/                                 # 审计摘要 JSON 与数据字典 CSV
    ├── splits/                                # 冻结切分索引与清洗日志
    ├── cv/                                    # 5 折 CV 汇总、OOF 预测、排列重要性与 Ridge 系数
    ├── evaluation/                            # 测试集预测、Bootstrap CI、亚组误差与敏感性表格
    └── figures/                               # fig1–fig5 高分辨率图表
```

---

## 4. 团队分工

- **Yuchao CHEN (61042404)**：数据溯源核查、数据字典、重复与异常审计、预处理流水线设计。
- **Zichong WANG (60728510)**：训练集探索性数据分析（EDA）、共线性诊断、Ridge 回归与特征组对比。
- **Tianhao Wu (60976749)**：Random Forest 与 Gradient Boosting 建模、受控超参搜索与复现流程打包。
- **Kairan Zhang (61077430)**：锁定测试集评估、配对 Bootstrap 置信区间、残差与亚组误差分析、敏感性检验。
