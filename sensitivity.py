"""Sensitivity analysis of the labeling assumption (instructor feedback).
The dataset has no exact bankruptcy dates, so 'last observed year = year before filing'
is an assumption. We re-run all four models under alternative definitions:
  main        : y=1 for the last observed year of a failed company (horizon 1 year)
  horizon_2   : y=1 for the last TWO observed years (bankruptcy within 2 years)
  no_gap      : main labeling, but failed companies with missing years are removed
                (their last observed year may not be the year just before the filing)
Because prevalence changes between settings, PR-AUC is also reported as a lift over
random guessing (PR-AUC / positive rate). Hyperparameters selected in the main setting
(results/selected_hparams.json) are reused. MLPs use 3 seeds here to limit run time."""
import os
import numpy as np
import pandas as pd
from config import RES_DIR, MLP_SEEDS
from features import load_and_label, prepare
from baselines import run_baselines, load_hparams
from mlp import run_mlps

SETTINGS = {"main": dict(horizon=1), "horizon_2": dict(horizon=2), "no_gap": dict(horizon=1, drop_gap_failed=True)}

HP = load_hparams()
BASE_HP = {k: HP[k] for k in ("LogReg", "RandomForest")}
PW = {k: HP[k]["pos_weight"] for k in ("MLP-1", "MLP-2")}

rows = []
for name, kw in SETTINGS.items():
    d = load_and_label(**kw)
    X, y = prepare(d)
    prev = y["test"].mean()
    print(f"\n== {name}: train positives={y['train'].sum()}, test positives={y['test'].sum()}, test rate={prev:.4f}")
    b_rows, _, _ = run_baselines(X, y, BASE_HP)
    m_rows, _, _ = run_mlps(X, y, PW, seeds=MLP_SEEDS[:3], verbose=False)
    res = pd.DataFrame(b_rows + m_rows).query("split == 'test'")
    for model, g in res.groupby("model", sort=False):
        rows.append({"setting": name, "model": model, "test_positives": int(y["test"].sum()),
                     "test_positive_rate": round(prev, 4),
                     "PR_AUC_mean": g.PR_AUC.mean(), "PR_AUC_std": g.PR_AUC.std() if len(g) > 1 else np.nan,
                     "lift_over_random": g.PR_AUC.mean() / prev,
                     "recall_mean": g.recall.mean(), "precision_mean": g.precision.mean()})

out = pd.DataFrame(rows).round(4)
os.makedirs(RES_DIR, exist_ok=True)
out.to_csv(f"{RES_DIR}/sensitivity_labeling.csv", index=False)
print(out.to_string(index=False))
