"""Conventional ML baselines: Logistic Regression and Random Forest.
Hyperparameters (including whether to use class weighting) are selected on the
VALIDATION set by PR-AUC, exactly like the ANN's class weighting -> fair comparison.
Outputs: results/tuning_baselines.csv, results/baseline_results.csv, results/selected_hparams.json"""
import os, json, itertools
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from config import SEED, RES_DIR
from features import load_and_label, prepare, split_masks, FEATURE_NAMES
from evaluation import choose_threshold, evaluate

GRIDS = {
    "LogReg": {"C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"]},
    "RandomForest": {"min_samples_leaf": [5, 20, 50, 100], "max_features": ["sqrt", 0.5],
                     "class_weight": [None, "balanced_subsample"]},
}


def make_model(name, n_estimators=500, **hp):
    if name == "LogReg":
        return LogisticRegression(max_iter=3000, random_state=SEED, **hp)
    return RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=SEED, **hp)


def tune(name, X, y):
    """Grid search: fit on train, score PR-AUC on validation. Test data is not used."""
    keys, rows, hps = list(GRIDS[name]), [], []
    for values in itertools.product(*GRIDS[name].values()):
        hp = dict(zip(keys, values))
        # 200 trees during the search to save time; the final model uses 500
        m = make_model(name, n_estimators=200, **hp).fit(X["train"], y["train"])
        rows.append({**hp, "val_PR_AUC": average_precision_score(y["val"], m.predict_proba(X["val"])[:, 1])})
        hps.append(hp)
    best = hps[max(range(len(rows)), key=lambda i: rows[i]["val_PR_AUC"])]
    table = pd.DataFrame(rows).sort_values("val_PR_AUC", ascending=False)
    return best, table


def run_baselines(X, y, hparams):
    """Fit with given hyperparameters, choose threshold on val, report val + test."""
    rows, probs, models = [], {}, {}
    for name, hp in hparams.items():
        m = make_model(name, **hp).fit(X["train"], y["train"])
        p_va, p_te = m.predict_proba(X["val"])[:, 1], m.predict_proba(X["test"])[:, 1]
        thr = choose_threshold(y["val"], p_va)
        for split, yy, p in [("val", y["val"], p_va), ("test", y["test"], p_te)]:
            rows.append({"model": name, "split": split, **evaluate(yy, p, thr)})
        probs[name], models[name] = p_te, m
    return rows, probs, models


def load_hparams():
    with open(f"{RES_DIR}/selected_hparams.json") as fh:
        return json.load(fh)


if __name__ == "__main__":
    os.makedirs(RES_DIR, exist_ok=True)
    d = load_and_label()
    X, y = prepare(d)

    selected, tables = {}, []
    for name in GRIDS:
        best, table = tune(name, X, y)
        selected[name] = best
        tables.append(table.assign(model=name))
        print(f"{name}: selected {selected[name]} (val PR-AUC {table.val_PR_AUC.iloc[0]:.4f})")
    pd.concat(tables).round(4).to_csv(f"{RES_DIR}/tuning_baselines.csv", index=False)

    path = f"{RES_DIR}/selected_hparams.json"
    try:
        allhp = json.load(open(path))
    except (FileNotFoundError, json.JSONDecodeError):
        allhp = {}
    allhp.update(selected)
    json.dump(allhp, open(path, "w"), indent=2)

    rows, probs, models = run_baselines(X, y, selected)
    res = pd.DataFrame(rows).round(4)
    res.to_csv(f"{RES_DIR}/baseline_results.csv", index=False)
    te = split_masks(d)[2]
    pd.DataFrame({"year": d.year[te].values, "company": d.company_name[te].values,
                  "y": y["test"], **probs}).to_csv(f"{RES_DIR}/test_predictions_baselines.csv", index=False)
    print(f"Random-guess PR-AUC on test = {y['test'].mean():.4f}")
    print(res.to_string(index=False))

    imp = pd.Series(models["RandomForest"].feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False)
    imp.round(4).to_csv(f"{RES_DIR}/rf_feature_importance.csv", header=["importance"])
