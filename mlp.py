"""Two ANN configurations (PyTorch): MLP-1 (one hidden layer, 32) and MLP-2 (two hidden layers, 64-32).
- Loss: BCEWithLogitsLoss with a positive-class weight. The weight is a hyperparameter selected
  on VALIDATION from {1 (no weighting), sqrt(neg/pos), neg/pos}; neg/pos is computed on TRAIN only
- Early stopping on validation PR-AUC; weights of the best epoch are restored
- Decision threshold chosen on validation (evaluation.choose_threshold)
- Each configuration is trained with 5 seeds -> mean ± std is reported"""
import os, copy, random, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from config import MLP_SEEDS, MLP_CFG, FIG_DIR, RES_DIR
from features import load_and_label, prepare, split_masks
from evaluation import choose_threshold, evaluate

ARCHS = ["MLP-1", "MLP-2"]
POS_WEIGHT_OPTIONS = {"none": 0.0, "sqrt": 0.5, "full": 1.0}   # weight = (neg/pos) ** exponent


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def build(arch, n_in):
    """No sigmoid in the output layer: BCEWithLogitsLoss applies it internally (numerically stable)."""
    if arch == "MLP-1":
        return nn.Sequential(nn.Linear(n_in, 32), nn.ReLU(), nn.Linear(32, 1))
    if arch == "MLP-2":
        return nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(0.2),
                             nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
                             nn.Linear(32, 1))
    raise ValueError(arch)


@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.sigmoid(model(torch.as_tensor(X))).squeeze(1).numpy()


def train(arch, seed, X_tr, y_tr, X_va, y_va, pw="full", cfg=MLP_CFG):
    set_seed(seed)
    model = build(arch, X_tr.shape[1])
    ratio = (y_tr == 0).sum() / (y_tr == 1).sum()            # train-only class ratio (~138)
    pos_weight = torch.tensor([ratio ** POS_WEIGHT_OPTIONS[pw]], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    Xt, yt = torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.float32)
    Xv, yv = torch.tensor(X_va), torch.tensor(y_va, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)

    hist, best, best_state, wait = [], -1.0, None, 0
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train(); total = 0.0
        for idx in torch.randperm(len(Xt), generator=g).split(cfg["batch_size"]):
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]).squeeze(1), yt[idx])
            loss.backward(); opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv).squeeze(1), yv).item()
        val_prauc = average_precision_score(y_va, predict(model, Xv))
        hist.append(dict(epoch=epoch, train_loss=total / len(Xt), val_loss=val_loss, val_PR_AUC=val_prauc))
        if val_prauc > best:
            best, best_state, wait = val_prauc, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


def tune_pos_weight(X, y, seeds=MLP_SEEDS[:3]):
    """Select the class weight per architecture by mean validation PR-AUC over 3 seeds."""
    rows = []
    for arch in ARCHS:
        for pw in POS_WEIGHT_OPTIONS:
            scores = [train(arch, s, X["train"], y["train"], X["val"], y["val"], pw=pw)[1].val_PR_AUC.max()
                      for s in seeds]
            rows.append({"model": arch, "pos_weight": pw, "val_PR_AUC_mean": np.mean(scores),
                         "val_PR_AUC_std": np.std(scores, ddof=1)})
            print(f"tuning {arch} pos_weight={pw}: val PR-AUC {np.mean(scores):.4f}")
    table = pd.DataFrame(rows)
    best = {a: table[table.model == a].sort_values("val_PR_AUC_mean").iloc[-1].pos_weight for a in ARCHS}
    return best, table


def run_mlps(X, y, pos_weights, seeds=MLP_SEEDS, verbose=True):
    """Train every architecture with every seed. Returns (rows, histories, test_probs)."""
    rows, histories, probs = [], {}, {}
    for arch in ARCHS:
        for seed in seeds:
            model, hist = train(arch, seed, X["train"], y["train"], X["val"], y["val"], pw=pos_weights[arch])
            p_va, p_te = predict(model, X["val"]), predict(model, X["test"])
            thr = choose_threshold(y["val"], p_va)
            best_ep = int(hist.val_PR_AUC.idxmax()) + 1
            for split, yy, p in [("val", y["val"], p_va), ("test", y["test"], p_te)]:
                rows.append({"model": arch, "seed": seed, "split": split, "best_epoch": best_ep,
                             "n_params": sum(q.numel() for q in model.parameters()),
                             **evaluate(yy, p, thr)})
            histories[(arch, seed)] = hist
            probs[(arch, seed)] = p_te
            if verbose:
                print(f"{arch} seed={seed} best_epoch={best_ep} val_PR_AUC={hist.val_PR_AUC.max():.4f}")
    return rows, histories, probs


if __name__ == "__main__":
    from plot_style import plt, COLORS, finish
    os.makedirs(RES_DIR, exist_ok=True); os.makedirs(FIG_DIR, exist_ok=True)
    d = load_and_label()
    X, y = prepare(d)
    best_pw, table = tune_pos_weight(X, y)
    table.round(4).to_csv(f"{RES_DIR}/tuning_mlp_pos_weight.csv", index=False)
    path = f"{RES_DIR}/selected_hparams.json"
    try:
        allhp = json.load(open(path))
    except (FileNotFoundError, json.JSONDecodeError):
        allhp = {}
    for a in ARCHS:
        allhp[a] = {"pos_weight": best_pw[a]}
    json.dump(allhp, open(path, "w"), indent=2)
    print("selected pos_weight:", best_pw)

    rows, histories, probs = run_mlps(X, y, best_pw)

    res = pd.DataFrame(rows)
    res.round(4).to_csv(f"{RES_DIR}/mlp_results_per_seed.csv", index=False)
    metrics = ["PR_AUC", "ROC_AUC", "precision", "recall", "F1", "TP", "FP_false_alarms", "FN_missed"]
    summary = res.groupby(["model", "split"])[metrics].agg(["mean", "std"]).round(4)
    summary.to_csv(f"{RES_DIR}/mlp_results_summary.csv")
    print(summary.xs("test", level="split").to_string())

    # Test probabilities of every seed (used by analysis.py)
    te = split_masks(d)[2]
    out = pd.DataFrame({"year": d.year[te].values, "company": d.company_name[te].values, "y": y["test"]})
    for (arch, seed), p in probs.items():
        out[f"{arch}_s{seed}"] = p
    out.to_csv(f"{RES_DIR}/test_predictions_mlp.csv", index=False)

    # Training curves (first seed)
    s0 = MLP_SEEDS[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for arch in ARCHS:
        h, col = histories[(arch, s0)], COLORS[arch]
        axes[0].plot(h.epoch, h.train_loss, color=col, lw=2, label=f"{arch} train")
        axes[0].plot(h.epoch, h.val_loss, color=col, lw=2, ls="--", label=f"{arch} val")
        axes[1].plot(h.epoch, h.val_PR_AUC, color=col, lw=2, label=arch)
        b = h.val_PR_AUC.idxmax()
        axes[1].scatter(h.epoch[b], h.val_PR_AUC[b], color=col, s=50, zorder=3)
    axes[0].set_title("BCE loss (with selected class weight)", loc="left"); axes[0].set_xlabel("Epoch")
    axes[1].set_title("Validation PR-AUC (dot = restored epoch)", loc="left"); axes[1].set_xlabel("Epoch")
    for ax in axes:
        ax.legend(frameon=False); finish(ax)
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/mlp_training_curves.png"); plt.close(fig)
