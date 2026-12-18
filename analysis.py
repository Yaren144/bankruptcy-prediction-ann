"""Results analysis on the TEST set (run after baselines.py and mlp.py):
- PR curves and confusion matrices of all four models
- bootstrap 95% confidence intervals for PR-AUC and for model differences
- error analysis: performance per year, caught vs missed bankruptcies, false alarms
For the MLPs, the confusion matrix / error analysis use the first seed (42);
mean ± std over 5 seeds is reported in results/mlp_results_summary.csv."""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score, confusion_matrix
from plot_style import plt, COLORS, INK, BLUE, finish
from config import FIG_DIR, RES_DIR, MLP_SEEDS
from features import load_and_label, make_features, split_masks

S0 = MLP_SEEDS[0]
base = pd.read_csv(f"{RES_DIR}/test_predictions_baselines.csv")
mlp = pd.read_csv(f"{RES_DIR}/test_predictions_mlp.csv")
assert (base.y.values == mlp.y.values).all() and (base.company.values == mlp.company.values).all()

y = base.y.values
P = {"LogReg": base.LogReg.values, "RandomForest": base.RandomForest.values,
     "MLP-1": mlp[f"MLP-1_s{S0}"].values, "MLP-2": mlp[f"MLP-2_s{S0}"].values}

# thresholds chosen on validation by baselines.py / mlp.py
br = pd.read_csv(f"{RES_DIR}/baseline_results.csv")
mr = pd.read_csv(f"{RES_DIR}/mlp_results_per_seed.csv")
THR = {m: br.query("model == @m and split == 'test'").threshold.iloc[0] for m in ("LogReg", "RandomForest")}
THR.update({m: mr.query("model == @m and seed == @S0 and split == 'test'").threshold.iloc[0] for m in ("MLP-1", "MLP-2")})

# ---------- 1) Precision-recall curves ----------
fig, ax = plt.subplots(figsize=(6.5, 5))
for m, p in P.items():
    prec, rec, _ = precision_recall_curve(y, p)
    ax.plot(rec, prec, color=COLORS[m], lw=2, label=f"{m} (PR-AUC {average_precision_score(y, p):.3f})")
    pred = p >= THR[m]
    tp = (pred & (y == 1)).sum()
    ax.scatter(tp / y.sum(), tp / max(pred.sum(), 1), color=COLORS[m], s=60, zorder=3, edgecolor="white")
ax.axhline(y.mean(), color="#777777", ls="--", lw=1, label=f"Random guess ({y.mean():.3f})")
ax.set_xlabel("Recall (share of bankruptcies caught)"); ax.set_ylabel("Precision (share of alarms that are correct)")
ax.set_title("Precision-recall curves, test 2015-2018\n(dot = operating point from validation threshold)", loc="left")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=9); finish(ax)
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/test_pr_curves.png"); plt.close(fig)

# ---------- 2) Confusion matrices ----------
fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, (m, p) in zip(axes, P.items()):
    cm = confusion_matrix(y, (p >= THR[m]).astype(int), labels=[0, 1])
    ax.imshow(np.log1p(cm), cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f2f6fc", BLUE]))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=12,
                    color="white" if np.log1p(cm[i, j]) > 6 else INK)
    ax.set_xticks([0, 1], ["Pred. alive", "Pred. bankrupt"]); ax.set_yticks([0, 1], ["Alive", "Bankrupt"])
    ax.set_title(f"{m} (thr = {THR[m]:.2f})", loc="left")
fig.suptitle("Confusion matrices on test (thresholds chosen on validation)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/test_confusion_matrices.png"); plt.close(fig)

# ---------- 3) Bootstrap confidence intervals ----------
rng = np.random.default_rng(0)
B = 1000
boot = {m: [] for m in P}
diffs = {"MLP-1 minus RandomForest": [], "MLP-1 minus MLP-2": [], "MLP-1 minus LogReg": []}
n = len(y)
for _ in range(B):
    idx = rng.integers(0, n, n)
    if y[idx].sum() == 0:
        continue
    s = {m: average_precision_score(y[idx], p[idx]) for m, p in P.items()}
    for m in P:
        boot[m].append(s[m])
    diffs["MLP-1 minus RandomForest"].append(s["MLP-1"] - s["RandomForest"])
    diffs["MLP-1 minus MLP-2"].append(s["MLP-1"] - s["MLP-2"])
    diffs["MLP-1 minus LogReg"].append(s["MLP-1"] - s["LogReg"])
ci = pd.DataFrame({k: {"estimate": (average_precision_score(y, P[k]) if k in P else
                                    np.mean(v)), "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5)}
                   for k, v in {**boot, **diffs}.items()}).T.round(4)
ci["share_of_bootstrap_samples_above_0"] = [np.nan] * len(P) + [round(np.mean(np.array(v) > 0), 3) for v in diffs.values()]
ci.to_csv(f"{RES_DIR}/bootstrap_pr_auc_ci.csv")
print(ci)

# ---------- 4) Error analysis ----------
d = load_and_label()
te = split_masks(d)[2]
feats = make_features(d)[te].reset_index(drop=True)
m = "MLP-1"
pred = P[m] >= THR[m]
df = pd.concat([base[["year", "company", "y"]], feats], axis=1)
df["p"] = P[m]; df["pred"] = pred.astype(int)

# 4a) per-year performance
per_year = df.groupby("year").apply(lambda g: pd.Series({
    "rows": len(g), "bankruptcies": int(g.y.sum()),
    "caught": int((g.pred & g.y).sum()), "false_alarms": int((g.pred & (g.y == 0)).sum()),
    "recall": (g.pred & g.y).sum() / max(g.y.sum(), 1),
    "PR_AUC": average_precision_score(g.y, g.p) if g.y.sum() else np.nan}), include_groups=False).round(3)
per_year.to_csv(f"{RES_DIR}/error_per_year_mlp1.csv")
print(per_year)

# 4b) who is caught, who is missed, who triggers false alarms (feature medians)
groups = {"caught bankruptcies (TP)": (df.y == 1) & df.pred.astype(bool),
          "missed bankruptcies (FN)": (df.y == 1) & ~df.pred.astype(bool),
          "false alarms (FP)": (df.y == 0) & df.pred.astype(bool),
          "correct alive (TN)": (df.y == 0) & ~df.pred.astype(bool)}
prof = pd.DataFrame({k: df.loc[v, feats.columns].median() for k, v in groups.items()}).T
prof.insert(0, "n", [int(v.sum()) for v in groups.values()])
prof.round(3).to_csv(f"{RES_DIR}/error_profiles_mlp1.csv")
print(prof.round(3).T)

# 4c) overlap of errors between models: are the missed bankruptcies the same?
missed = {k: set(np.where((y == 1) & (p < THR[k]))[0]) for k, p in P.items()}
pos = set(np.where(y == 1)[0])
overlap = pd.DataFrame({"missed_by_model": {k: len(v) for k, v in missed.items()}})
overlap.loc["missed by ALL four models", "missed_by_model"] = len(set.intersection(*missed.values()))
overlap.loc["caught by at least one model", "missed_by_model"] = len(pos - set.intersection(*missed.values()))
overlap.to_csv(f"{RES_DIR}/error_overlap.csv")
print(overlap)

# figure: missed vs caught bankruptcies on the three most important ratios
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, c in zip(axes, ["mv_tl", "tl_ta", "roa"]):
    lo, hi = feats[c].quantile(0.01), feats[c].quantile(0.99)
    data = [df.loc[groups[g], c].clip(max(lo, 1e-3) if c == "mv_tl" else lo, hi) for g in ["caught bankruptcies (TP)", "missed bankruptcies (FN)",
                                                         "false alarms (FP)", "correct alive (TN)"]]
    bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops={"color": INK})
    for patch, col in zip(bp["boxes"], ["#f47230", "#f2a600", "#ee7fac", "#257de0"]):
        patch.set_facecolor(col); patch.set_alpha(0.85)
    if c == "mv_tl":
        ax.set_yscale("log"); c = "mv_tl (log scale)"
    ax.set_xticks([1, 2, 3, 4], ["TP", "FN", "FP", "TN"]); ax.set_title(c, loc="left"); finish(ax)
fig.suptitle("MLP-1 error analysis on test: missed bankruptcies (FN) look healthier; false alarms (FP) look distressed",
             x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/error_analysis_mlp1.png"); plt.close(fig)

# ---------- 5) Final comparison table (test) ----------
mlp_sum = mr[mr.split == "test"].groupby("model")[["PR_AUC", "ROC_AUC", "precision", "recall", "F1", "TP", "FP_false_alarms", "FN_missed"]]
rows = []
for name in ("LogReg", "RandomForest"):
    r = br.query("model == @name and split == 'test'").iloc[0]
    rows.append({"model": name, **{k: f"{r[k]:.3f}" if isinstance(r[k], float) else r[k]
                                   for k in ["PR_AUC", "ROC_AUC", "precision", "recall", "F1", "TP", "FP_false_alarms", "FN_missed"]}})
for name, g in mlp_sum:
    rows.append({"model": f"{name} (5 seeds)", **{k: f"{g[k].mean():.3f} ± {g[k].std():.3f}" if k in ("PR_AUC", "ROC_AUC", "precision", "recall", "F1")
                                       else f"{g[k].mean():.1f} ± {g[k].std():.1f}" for k in g.columns}})
rows.insert(0, {"model": "Random guess", "PR_AUC": f"{y.mean():.3f}", "ROC_AUC": "0.500"})
final = pd.DataFrame(rows).fillna("-")
final.to_csv(f"{RES_DIR}/final_comparison_test.csv", index=False)
print(final.to_string(index=False))
