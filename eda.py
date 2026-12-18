"""Exploratory data analysis -> figures/eda_*.png, results/eda_summary.csv, results/split_summary.csv
Distributions and correlations are computed on the TRAINING years only, so that no
modelling decision is based on validation or test data."""
import os
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from plot_style import plt, BLUE, ORANGE, INK, finish
from config import FIG_DIR, RES_DIR
from features import load_and_label, make_features, split_masks

os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)

d = load_and_label()
f = make_features(d)
tr, va, te = split_masks(d)

# 1) Positive rate per fiscal year, with split boundaries
rate = d.groupby("year").y.mean() * 100
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.bar(rate.index, rate.values, color=BLUE, width=0.8)
for x in (2011.5, 2014.5):
    ax.axvline(x, color="#777777", ls="--", lw=1)
ymax = rate.max() * 1.25
for x, lab in [(2005, "Train"), (2013, "Val"), (2016.5, "Test")]:
    ax.text(x, ymax * 0.93, lab, ha="center", color=INK)
ax.set_ylim(0, ymax); ax.set_xticks(range(1999, 2019, 2))
ax.set_xlabel("Fiscal year"); ax.set_ylabel("Bankrupt next year (%)")
ax.set_title("Positive rate by year (after relabeling)", loc="left"); finish(ax)
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/eda_positive_rate_by_year.png"); plt.close(fig)

# 2) Feature distributions by class (train, clipped to 1st-99th percentile for readability)
ft = f[tr].clip(f[tr].quantile(0.01), f[tr].quantile(0.99), axis=1)
yt = d.y[tr]
cols = list(f.columns)
fig, axes = plt.subplots(3, 4, figsize=(12, 8))
for ax, c in zip(axes.flat, cols):
    bp = ax.boxplot([ft.loc[yt == 0, c], ft.loc[yt == 1, c]], widths=0.6,
                    patch_artist=True, showfliers=False, medianprops={"color": INK})
    for patch, col in zip(bp["boxes"], (BLUE, ORANGE)):
        patch.set_facecolor(col); patch.set_alpha(0.85)
    ax.set_xticks([1, 2], ["Alive (0)", "Bankrupt (1)"])
    ax.set_title(c, loc="left"); finish(ax)
axes.flat[-1].axis("off")
fig.suptitle("Feature distributions by class (train, 1999-2011)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/eda_feature_boxplots.png"); plt.close(fig)

# 3) Correlation matrix (train)
corr = ft.corr()
cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#f2f2f2", ORANGE])
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
ax.set_yticks(range(len(cols)), cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7, color=INK)
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("Feature correlations (train)", loc="left")
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/eda_correlation.png"); plt.close(fig)

# 4) Summary tables
summary = pd.DataFrame({
    "median_alive": f[tr][yt == 0].median(),
    "median_bankrupt": f[tr][yt == 1].median(),
    "missing_rate": f.isna().mean(),
}).round(3)
summary.to_csv(f"{RES_DIR}/eda_summary.csv")
split = pd.DataFrame({
    s: {"years": y, "rows": int(m.sum()), "companies": d.company_name[m].nunique(),
        "positives": int(d.y[m].sum()), "positive_rate_%": round(d.y[m].mean() * 100, 2)}
    for s, m, y in [("train", tr, "1999-2011"), ("val", va, "2012-2014"), ("test", te, "2015-2018")]
}).T
split.to_csv(f"{RES_DIR}/split_summary.csv")

# 5) Data validation: accounting identities confirm the variable mapping
checks = {"X13 = X9 - X2 (gross profit)": ((d.X13 - (d.X9 - d.X2)).abs() < 0.01).mean(),
          "X12 = X4 - X3 (EBIT)": ((d.X12 - (d.X4 - d.X3)).abs() < 0.01).mean()}
pd.Series(checks, name="share_of_rows_holding").round(4).to_csv(f"{RES_DIR}/data_validation.csv")
print(summary, "\n", split, "\n", checks)
