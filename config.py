"""Shared experiment settings (single source of truth)."""
DATA_PATH = "american_bankruptcy.csv"

# Time-based split by fiscal year (same as the dataset authors' benchmark split)
TRAIN_YEARS = (1999, 2011)
VAL_YEARS = (2012, 2014)
TEST_YEARS = (2015, 2018)

SEED = 42                      # seed for scikit-learn models
MLP_SEEDS = [42, 43, 44, 45, 46]  # each ANN is trained with 5 seeds -> mean ± std

MLP_CFG = dict(lr=1e-3, weight_decay=1e-4, batch_size=256, max_epochs=100, patience=10)

FIG_DIR = "figures"
RES_DIR = "results"
