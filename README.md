# Corporate Bankruptcy Prediction for U.S. Public Companies with ANNs



**Task.** Given one fiscal year of accounting data for a U.S. public company, predict whether it will file for bankruptcy (Chapter 7 or 11) in the **next fiscal year**. Binary classification, heavily imbalanced (about 1% positives).

**Comparison.** Two ANN configurations (MLP-1, MLP-2) against two conventional models (Logistic Regression, Random Forest). All four use the same features, the same time-based split and the same evaluation protocol.

## 1. Dataset

| | |
|---|---|
| Source used | *American Companies Bankruptcy Prediction Dataset*, Kaggle (`american_bankruptcy.csv`): https://www.kaggle.com/datasets/utkarshx27/american-companies-bankruptcy-prediction-dataset |
| Original source | Lombardo et al. (2022), GitHub `sowide/bankruptcy_dataset` |
| Size | 78,682 firm-year rows, 8,971 companies, fiscal years 1999-2018, NYSE and NASDAQ |
| Raw inputs | 18 accounting variables X1-X18 (Kaggle data card), in millions of USD |

**Why the Kaggle copy and not the GitHub CSV.** In the GitHub CSV, about 23% of the values have a corrupted number format: the thousands separator was read as a decimal point (for example, `701.854` instead of `701854`). Its column order also differs from the documented order, and X14 and X17 are identical in every row. The Kaggle copy does not have these problems. Two accounting identities hold in 100% of its rows (`X13 = X9 - X2` for gross profit and `X12 = X4 - X3` for EBIT), which confirms the variable mapping (`results/data_validation.csv`).

### Target relabeling and prediction horizon
In the raw file, `status_label` is defined at company level: every year of a company that eventually failed is labeled `failed`. We relabel each row:

- **y = 1** for the **last observed fiscal year** of a failed company. The features of year *t* are used to predict a bankruptcy filing in year *t+1*. This follows the dataset authors' definition.
- **y = 0** for every other firm-year. This includes the earlier years of companies that failed later: in those years, the company did not go bankrupt in the following year.

After relabeling there are 609 positive firm-years (one per failed company).

The dataset contains **no exact bankruptcy dates**, so this relabeling is an assumption. We test it in a sensitivity analysis (Section 5).

### Inputs (11 features, `features.py`)
| Feature | Definition | Meaning |
|---|---|---|
| wc_ta | (X1 - X14) / X10 | working capital / total assets (Altman) |
| re_ta | X15 / X10 | retained earnings / total assets (Altman) |
| ebit_ta | X12 / X10 | EBIT / total assets (Altman) |
| mv_tl | X8 / X17 | market value / total liabilities (Altman) |
| sales_ta | X9 / X10 | sales / total assets (Altman) |
| roa | X6 / X10 | net income / total assets |
| tl_ta | X17 / X10 | leverage |
| cur_ratio | X1 / X14 | liquidity |
| ltd_ta | X11 / X10 | long-term debt / total assets |
| log_ta, log_mv | log(1 + X10), log(1 + X8) | firm size |

We use ratios instead of raw values because raw values scale with firm size and are extremely skewed. The five Altman (1968) Z-score ratios are the classical predictors of bankruptcy.

### Split and preprocessing (no leakage)
| Split | Fiscal years | Rows | Positives | Positive rate |
|---|---|---|---|---|
| Train | 1999-2011 | 55,927 | 403 | 0.72% |
| Validation | 2012-2014 | 10,473 | 87 | 0.83% |
| Test | 2015-2018 | 12,282 | 119 | 0.97% |

- **Time-based split.** The models learn from the past and are evaluated on later years, as they would be used in practice. A company can appear in more than one split, but always with different years. This is realistic, because we predict the future of companies we already know.
- **Preprocessing.** Median imputation, clipping to the 1st-99th percentile, then standardization. All statistics are fitted on train only and then applied unchanged to validation and test (`Preprocessor`).
- **Class weights.** The negative/positive ratio is computed on train only.
- **Selection on validation.** All hyperparameters and decision thresholds are selected on validation. The test set is used once, for final reporting.

## 2. Models

| Model | Architecture / settings | Parameters |
|---|---|---|
| **MLP-1** | 11 → 32 (ReLU) → 1 | 417 |
| **MLP-2** | 11 → 64 (ReLU, dropout 0.2) → 32 (ReLU, dropout 0.2) → 1 | 2,881 |
| Logistic Regression | L2-regularized, C selected on validation | 12 |
| Random Forest | 500 trees; `min_samples_leaf`, `max_features`, class weighting selected on validation | - |

**ANN training (`mlp.py`, PyTorch).**
- **Output and loss.** A single logit output, trained with `BCEWithLogitsLoss` (the sigmoid is applied inside the loss). The positive-class weight is chosen on validation from {1, sqrt(neg/pos), neg/pos}; sqrt(neg/pos) ≈ 11.7 was selected for both MLPs.
- **Optimization.** Adam (lr = 1e-3, weight decay = 1e-4), batch size 256, at most 100 epochs.
- **Early stopping.** Training stops when validation PR-AUC has not improved for 10 epochs, and the best epoch's weights are restored.
- **Seeds.** Each configuration is trained with 5 seeds, and results are reported as mean ± std.

**Fair tuning.** All four models get the same kind of tuning: a small grid search on validation PR-AUC. The grids are in `results/tuning_baselines.csv` and `results/tuning_mlp_pos_weight.csv`, and the selected values in `results/selected_hparams.json`.

## 3. Evaluation protocol
- **Main metric: PR-AUC (average precision).** With about 1% positives, ROC-AUC looks optimistic for every model (about 0.90). A random classifier has a PR-AUC equal to the positive rate (0.010 on test).
- **Metrics at a decision threshold.** We also report precision, recall, F1, false alarms (FP) and missed bankruptcies (FN). The threshold maximizes F1 on validation and is then applied unchanged to test.
- **Uncertainty.** 95% bootstrap confidence intervals (1,000 resamples of the test set) are given for PR-AUC and for differences between models.

## 4. Results (test set, 2015-2018)

| Model | PR-AUC | ROC-AUC | Precision | Recall | Caught / 119 | False alarms |
|---|---|---|---|---|---|---|
| Random guess | 0.010 | 0.500 | - | - | - | - |
| Logistic Regression | 0.162 | 0.896 | 0.18 | 0.29 | 35 | 160 |
| Random Forest | 0.305 | 0.933 | 0.26 | 0.42 | 50 | 144 |
| **MLP-1** (5 seeds) | **0.312 ± 0.031** | 0.930 ± 0.002 | 0.21 ± 0.02 | 0.47 ± 0.03 | 55.6 ± 3.2 | 212 ± 39 |
| MLP-2 (5 seeds) | 0.283 ± 0.014 | 0.928 ± 0.003 | 0.22 ± 0.03 | 0.41 ± 0.08 | 48.4 ± 9.6 | 177 ± 57 |

The values above are from one full run. Re-running on another machine can change the MLP values slightly (about ±0.01 PR-AUC), because dropout and parallel computation are not fully deterministic across platforms.

**Bootstrap 95% CI (MLPs: seed 42):**
- MLP-1 minus Random Forest: −0.01 [−0.07, 0.04]. No significant difference.
- MLP-1 minus MLP-2: +0.03 [0.00, 0.06].
- MLP-1 minus Logistic Regression: +0.13 [0.07, 0.18].

### Key findings
1. **Non-linear models clearly beat the linear baseline.** MLP-1 and Random Forest have about twice the PR-AUC of Logistic Regression, and about 31 times that of random guessing. Interactions between ratios matter (for example, high leverage together with negative profitability).
2. **The ANN does not significantly beat a tuned Random Forest.** With 11 tabular inputs, MLP-1 and Random Forest perform the same within statistical uncertainty. Which one ranks first changes between labeling settings (Section 5).
3. **More depth does not help.** MLP-2 has 7 times more parameters, but its PR-AUC is lower than MLP-1's (0.283 vs 0.312), and its threshold-based results (recall, number of bankruptcies caught) vary more across seeds. One hidden layer has enough capacity for 11 inputs.
4. **Tuning the baseline changed the conclusion.** A first, untuned Random Forest with class weighting reached only 0.137 PR-AUC, which made the ANN look about two times better. After a fair validation-based search, the gap disappeared. Strong class weighting hurt the ranking quality of all models. Imbalance is better handled by selecting the threshold on validation.
5. **Practical use.** At the validation-chosen threshold, MLP-1 catches about 47% of bankruptcies. For each correct alarm there are about 4 false alarms. In total it raises about 270 alarms over roughly 12,300 test firm-years, i.e. it flags about 2% of firms. This is useful as a **screening / watch-list tool**, not as an automatic decision.

### Error analysis (`analysis.py`)
- **Missed bankruptcies look healthier on paper than caught ones.** Their median market value / liabilities is 0.38 (caught: 0.04) and their current ratio is 1.20 (caught: 0.49). Many failures are not visible in the previous year's accounts. Possible reasons are sudden events, debt maturities, or a market that has not priced the distress yet.
- **False alarms look as distressed as true bankruptcies.** Median leverage is about 1.1 and retained earnings / assets about −1.7. These are firms in deep financial trouble that did not file the following year: they may have restructured, been acquired, or failed later.
- **Some bankruptcies are missed by every model.** 56 of the 119 test bankruptcies are missed by all four models. This points to a limit of the information in annual accounting ratios, not to a weakness of one particular model.
- **Recall varies by year,** from 0.38 to 0.58 (`results/error_per_year_mlp1.csv`).

## 5. Sensitivity analysis of the labeling assumption (`sensitivity.py`)
| Setting | Description | Test positives | RF PR-AUC | MLP-1 PR-AUC | MLP-2 PR-AUC | LogReg PR-AUC |
|---|---|---|---|---|---|---|
| main | last observed year = 1 | 119 | 0.305 | 0.309 | 0.278 | 0.162 |
| horizon_2 | last two years = 1 (bankruptcy within 2 years) | 202 | 0.265 | 0.294 | 0.280 | 0.148 |
| no_gap | failed firms with missing years removed | 105 | 0.279 | 0.269 | 0.248 | 0.150 |

(MLPs: mean over 3 seeds; full table with lift over random in `results/sensitivity_labeling.csv`.)

The conclusions do not change under any of the three labeling definitions. MLP-1 and Random Forest stay roughly equal, MLP-2 does not improve on MLP-1, and Logistic Regression remains clearly weaker.

## 6. Limitations
- **No exact bankruptcy dates.** The "last observed year" may not be exactly one year before the filing; 48 failed companies have gaps in their yearly records. We checked how much this matters with the sensitivity analysis, but we cannot fully verify it.
- **End-of-data effect.** Companies whose last observed year is 2018 are labeled from the dataset's status. Their later history is not observed.
- **Few positives.** There are 87 validation and 119 test positives, so the metrics have wide confidence intervals and validation PR-AUC fluctuates between epochs.
- **Correlated observations.** The bootstrap resamples firm-years and does not account for the correlation between years of the same company.
- **Anonymized companies.** Company names are anonymized (C_1, C_2, ...), so results cannot be checked against real events. Only accounting variables are used, with no market prices over time and no text or macroeconomic data.
- **Changing prevalence.** The positive rate changes over time (it peaks around 2007-2008), so the class prior differs between train and test.

## 7. How to reproduce
```bash
python -m venv venv && venv\Scripts\activate      # Windows (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt                   # CPU-only torch: pip install torch --index-url https://download.pytorch.org/whl/cpu
# put american_bankruptcy.csv (Kaggle) in this folder
python run_all.py                                 # about 10-15 minutes on a laptop CPU
```
All settings are in `config.py`. Outputs are written to `figures/` and `results/`.

| File | Purpose |
|---|---|
| `config.py` | split years, seeds, training settings |
| `features.py` | loading, relabeling, feature engineering, train-only preprocessing |
| `eda.py` | exploratory figures and summary tables |
| `evaluation.py` | shared metrics and validation threshold selection |
| `baselines.py` | Logistic Regression and Random Forest (validation grid search) |
| `mlp.py` | MLP-1 and MLP-2 in PyTorch (class-weight selection, 5 seeds, training curves) |
| `analysis.py` | PR curves, confusion matrices, bootstrap CIs, error analysis |
| `sensitivity.py` | labeling sensitivity analysis |
| `run_all.py` | runs everything in order |

## 8. References and resources
- Lombardo, G., Pellegrino, M., Adosoglou, G., Cagnoni, S., Pardalos, P. M., & Poggi, A. (2022). Machine Learning for Bankruptcy Prediction in the American Stock Market: Dataset and Benchmarks. *Future Internet*, 14(8), 244.
- Altman, E. I. (1968). Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy. *The Journal of Finance*, 23(4), 589-609.
- Kaggle: American Companies Bankruptcy Prediction Dataset (link above).
- Libraries: NumPy, pandas, scikit-learn, PyTorch, Matplotlib.
