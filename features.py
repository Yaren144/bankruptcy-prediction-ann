"""Data loading, target relabeling, feature engineering and leakage-free preprocessing."""
import numpy as np
import pandas as pd
from config import DATA_PATH, TRAIN_YEARS, VAL_YEARS, TEST_YEARS


def load_and_label(path=DATA_PATH, horizon=1, drop_gap_failed=False):
    """Load the Kaggle CSV and build the binary target y.

    In the raw file, status_label is company-level: every year of a company that
    eventually failed is marked 'failed'. We relabel at firm-year level:
      y = 1 only for the last `horizon` observed fiscal year(s) of a failed company
            (main setting: horizon=1 -> features of year t predict a filing in t+1)
      y = 0 for every other firm-year.
    drop_gap_failed=True removes failed companies with missing years, whose last
    observed year may not be the year just before the filing (sensitivity check).
    """
    d = pd.read_csv(path, encoding="utf-8-sig")       # file starts with a BOM
    d = d.sort_values(["company_name", "year"]).reset_index(drop=True)

    failed = d.groupby("company_name").status_label.transform(lambda s: (s == "failed").any())
    if drop_gap_failed:
        has_gap = d.groupby("company_name").year.transform(lambda s: (s.diff() > 1).any())
        d = d[~(failed & has_gap)].reset_index(drop=True)
        failed = d.groupby("company_name").status_label.transform(lambda s: (s == "failed").any())

    # rank 0 = last observed year of the company, 1 = the year before, ...
    rank_from_end = d.groupby("company_name").cumcount(ascending=False)
    d["y"] = (failed & (rank_from_end < horizon)).astype(int)
    return d


def split_masks(d):
    """Boolean masks for the time-based train / validation / test split."""
    tr = d.year.between(*TRAIN_YEARS)
    va = d.year.between(*VAL_YEARS)
    te = d.year.between(*TEST_YEARS)
    return tr, va, te


def safe_div(a, b):
    out = a / b.replace(0, np.nan)                    # division by zero -> NaN
    return out.replace([np.inf, -np.inf], np.nan)


FEATURE_NAMES = ["wc_ta", "re_ta", "ebit_ta", "mv_tl", "sales_ta",
                 "roa", "tl_ta", "cur_ratio", "ltd_ta", "log_ta", "log_mv"]


def make_features(d):
    """11 inputs: 5 Altman (1968) Z-score ratios, 4 extra ratios, 2 size variables.

    Variable codes (Kaggle data card): X1 current assets, X6 net income, X8 market value,
    X9 net sales, X10 total assets, X11 long-term debt, X12 EBIT, X14 current liabilities,
    X15 retained earnings, X17 total liabilities.
    """
    f = pd.DataFrame(index=d.index)
    # Altman Z-score ratios
    f["wc_ta"] = safe_div(d.X1 - d.X14, d.X10)        # working capital / total assets
    f["re_ta"] = safe_div(d.X15, d.X10)               # retained earnings / total assets
    f["ebit_ta"] = safe_div(d.X12, d.X10)             # EBIT / total assets
    f["mv_tl"] = safe_div(d.X8, d.X17)                # market value / total liabilities
    f["sales_ta"] = safe_div(d.X9, d.X10)             # sales / total assets
    # additional ratios
    f["roa"] = safe_div(d.X6, d.X10)                  # return on assets
    f["tl_ta"] = safe_div(d.X17, d.X10)               # leverage (debt ratio)
    f["cur_ratio"] = safe_div(d.X1, d.X14)            # liquidity (current ratio)
    f["ltd_ta"] = safe_div(d.X11, d.X10)              # long-term debt / total assets
    # firm size (log-transformed, raw values are heavily skewed)
    f["log_ta"] = np.log1p(d.X10.clip(lower=0))
    f["log_mv"] = np.log1p(d.X8.clip(lower=0))
    return f[FEATURE_NAMES]


class Preprocessor:
    """Median imputation -> 1st/99th percentile clipping -> standardization.
    All statistics are learned from the TRAINING set only (no data leakage)."""

    def fit(self, f):
        self.median = f.median()
        self.lo, self.hi = f.quantile(0.01), f.quantile(0.99)
        g = f.fillna(self.median).clip(self.lo, self.hi, axis=1)
        self.mean, self.std = g.mean(), g.std()
        return self

    def transform(self, f):
        g = f.fillna(self.median).clip(self.lo, self.hi, axis=1)
        return (g - self.mean) / self.std


def prepare(d):
    """Return (X, y) arrays for train / val / test, preprocessing fitted on train only."""
    f = make_features(d)
    tr, va, te = split_masks(d)
    pre = Preprocessor().fit(f[tr])
    X = {k: pre.transform(f[m]).values.astype(np.float32) for k, m in zip(("train", "val", "test"), (tr, va, te))}
    y = {k: d.y[m].values for k, m in zip(("train", "val", "test"), (tr, va, te))}
    return X, y
