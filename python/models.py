"""B：logistic regression 和 MLP（規格書 5.4、5.5）。

讀 build.py 產生的 X_{split}.npy、y_{split}.npy、group_{split}.npy，在 results/ 輸出
  weights/lr.pt、weights/mlp_s{seed}.pt、weights/mean.npy、weights/std.npy
  scores/scores_{model}_{split}.npy    每列一個分數，列順序同 X
  history_{model}.json                 每個 epoch 的 val AUC

LR 和 MLP 共用同一套訓練流程，差別只有模型結構。

用法：
  python python/models.py --model lr --sklearn-check
  python python/models.py --model mlp --seeds 42 43 44
test 的分數要明講才算：--splits val test
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from build import downsample
from feat_content import ROOT

DEFAULT_IMBALANCE = "weight"  # E4 定案（決策紀錄 D13）


def fit_scaler(X, chunk=500_000):
    """train 全部列（不下採樣）的平均和標準差。整欄是常數時標準差設 1。"""
    total = np.zeros(X.shape[1])
    square = np.zeros(X.shape[1])
    for start in range(0, len(X), chunk):
        part = np.asarray(X[start:start + chunk], np.float64)
        total += part.sum(axis=0)
        square += (part ** 2).sum(axis=0)
    mean = total / len(X)
    std = np.sqrt(np.maximum(square / len(X) - mean ** 2, 0))
    std[std < 1e-6] = 1
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(X, mean, std):
    out = np.array(X, np.float32)  # 複製一份，原陣列（可能是唯讀的 memmap）不動
    out -= mean
    out /= std
    return out


def make_model(kind, in_dim, hidden=64):
    if kind == "lr":
        model = nn.Linear(in_dim, 1)
        nn.init.zeros_(model.weight)
        nn.init.zeros_(model.bias)
        return model
    model = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    for layer in (model[0], model[2]):
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.zeros_(layer.bias)
    return model


def forward(model, X_std, batch=65536):
    """X_std 是已經標準化的矩陣，回傳每列的點擊分數（0 到 1）。"""
    model.eval()
    with torch.no_grad():
        parts = [torch.sigmoid(model(torch.from_numpy(X_std[s:s + batch])).squeeze(1))
                 for s in range(0, len(X_std), batch)]
    return torch.cat(parts).numpy()


def predict(model, X_raw, mean, std):
    """未標準化的特徵 → 分數。批次算分和 demo 現場算分都用這個函式。"""
    return forward(model, standardize(X_raw, mean, std))


def load_model(path):
    saved = torch.load(path, weights_only=True)
    model = make_model(saved["kind"], saved["in_dim"], saved["hidden"])
    model.load_state_dict(saved["state_dict"])
    return model


def group_auc(y, score, group):
    """每次曝光各算 AUC 再平均，同分算一半；全部同標籤的曝光跳過。"""
    y, score, group = np.asarray(y, np.float64), np.asarray(score), np.asarray(group)
    order = np.lexsort((score, group))
    g, s, label = group[order], score[order], y[order]
    new_group = np.r_[True, g[1:] != g[:-1]]
    new_tie = new_group | np.r_[True, s[1:] != s[:-1]]
    tie_start = np.flatnonzero(new_tie)
    tie_end = np.r_[tie_start[1:], len(y)] - 1
    gid = np.cumsum(new_group) - 1
    rank = ((tie_start + tie_end) / 2)[np.cumsum(new_tie) - 1] - np.flatnonzero(new_group)[gid] + 1

    pos = np.bincount(gid, weights=label)
    neg = np.bincount(gid) - pos
    rank_sum = np.bincount(gid, weights=rank * label)
    ok = (pos > 0) & (neg > 0)
    return float(np.mean((rank_sum[ok] - pos[ok] * (pos[ok] + 1) / 2) / (pos[ok] * neg[ok])))


def training_data(data_dir, mean, std, imbalance):
    """回傳標準化後的訓練資料、標籤、正類權重。imbalance：downsample、none、weight。"""
    X = np.load(data_dir / "X_train.npy", mmap_mode="r")
    y = np.load(data_dir / "y_train.npy")
    rows = np.arange(len(y))
    if imbalance == "downsample":
        rows = downsample(y, np.load(data_dir / "group_train.npy"))  # 和 LightGBM 用同一批列
    y = y[rows].astype(np.float32)
    pos_weight = float((y == 0).sum() / (y == 1).sum()) if imbalance == "weight" else 1.0
    return standardize(X[rows], mean, std), y, pos_weight


def train(model, X, y, val, seed, lr=0.05, l2=1e-4, decay=0.7, batch=1024, epochs=20,
          patience=None, pos_weight=1.0, weight=None, log=print):
    """mini-batch SGD（momentum 0.9），學習率每個 epoch 乘 decay。

    固定學習率時 val AUC 會上下跳，挑最好的一次等於挑雜訊。
    預設跑滿 epochs 個 epoch，取 val AUC 最高的那一次（決策紀錄 D14）。
    patience 給整數時，val AUC 連續這麼多次沒進步就提早停；前幾個 epoch 的 val AUC 會小幅起伏，
    patience=3 曾讓一個 seed 在第 4 個 epoch 就停下來。

    val 是 (標準化後的 X, y, group)。val 給 None 時不看 val，跑滿 epochs 後直接用最後一次的權重
    （V13 打亂標籤用：val 的標籤是真的，拿來挑 epoch 等於放進正確答案）。
    weight 給每一列各自的權重（V13 的「曝光內權重相等」用）；有給時 pos_weight 不使用。
    """
    X_t, y_t = torch.from_numpy(X), torch.from_numpy(y)
    w_t = None if weight is None else torch.from_numpy(np.asarray(weight, np.float32))
    params = [
        {"params": [p for p in model.parameters() if p.dim() > 1], "weight_decay": l2},
        {"params": [p for p in model.parameters() if p.dim() == 1], "weight_decay": 0.0},  # 截距不懲罰
    ]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight),
                                   reduction="mean" if w_t is None else "none")
    shuffle = torch.Generator().manual_seed(seed)

    best_auc, best_state, waited, history = -1.0, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for rows in torch.randperm(len(y_t), generator=shuffle).split(batch):
            optimizer.zero_grad()
            loss = loss_fn(model(X_t[rows]).squeeze(1), y_t[rows])
            if w_t is not None:
                loss = (loss * w_t[rows]).mean()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(rows)
        scheduler.step()
        auc = float("nan") if val is None else group_auc(val[1], forward(model, val[0]), val[2])
        history.append({"epoch": epoch, "train_loss": total / len(y_t), "val_auc": auc})
        log(f"  epoch {epoch:2d}  loss {total / len(y_t):.4f}  val AUC {auc:.4f}")
        if val is None:
            continue
        if auc > best_auc:
            best_auc, best_state, waited = auc, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if patience is not None and waited >= patience:
                break
    if val is None:
        return None, history
    model.load_state_dict(best_state)
    return best_auc, history


def sklearn_val_auc(X, y, val, l2, pos_weight=1.0):
    """V6：同一份資料、同樣的 λ，用 scikit-learn 訓練 LR 的 val AUC。"""
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(C=1 / (l2 * len(y)), max_iter=300,
                               class_weight={0: 1.0, 1: pos_weight})
    model.fit(X, y)
    return group_auc(val[1], model.predict_proba(val[0])[:, 1], val[2])


def run(kind, data_dir, out_dir, seeds=(42,), lr=0.05, l2=1e-4, hidden=64,
        imbalance=DEFAULT_IMBALANCE, epochs=20, splits=("val",), sklearn_check=False, log=print,
        decay=0.7):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    weights, scores = out_dir / "weights", out_dir / "scores"
    weights.mkdir(parents=True, exist_ok=True)
    scores.mkdir(parents=True, exist_ok=True)

    mean, std = fit_scaler(np.load(data_dir / "X_train.npy", mmap_mode="r"))
    np.save(weights / "mean.npy", mean)
    np.save(weights / "std.npy", std)
    X, y, pos_weight = training_data(data_dir, mean, std, imbalance)
    val = (standardize(np.load(data_dir / "X_val.npy"), mean, std),
           np.load(data_dir / "y_val.npy"), np.load(data_dir / "group_val.npy"))
    log(f"訓練 {len(y)} 列（{imbalance}），val {len(val[1])} 列，{X.shape[1]} 維")

    results = {}
    # 預設做法的檔名不加記號；其他做法加上名稱，E4 三種才不會互相覆蓋
    base = kind if imbalance == DEFAULT_IMBALANCE else f"{kind}_{imbalance}"
    for seed in (seeds[:1] if kind == "lr" else seeds):
        name = base if kind == "lr" else f"{base}_s{seed}"
        log(f"{name}：lr={lr} λ={l2}" + (f" hidden={hidden}" if kind == "mlp" else ""))
        torch.manual_seed(seed)
        model = make_model(kind, X.shape[1], hidden)
        auc, history = train(model, X, y, val, seed, lr=lr, l2=l2, decay=decay, epochs=epochs,
                             pos_weight=pos_weight, log=log)
        torch.save({"kind": kind, "in_dim": X.shape[1], "hidden": hidden,
                    "state_dict": model.state_dict(),
                    "config": {"seed": seed, "lr": lr, "l2": l2, "decay": decay,
                               "imbalance": imbalance}},
                   weights / f"{name}.pt")
        (out_dir / f"history_{name}.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        for split in splits:
            raw = np.load(data_dir / f"X_{split}.npy", mmap_mode="r")
            np.save(scores / f"scores_{name}_{split}.npy", predict(model, raw, mean, std))
        results[name] = auc
        log(f"{name} 最好的 val AUC：{auc:.4f}")

    if sklearn_check:
        if kind != "lr" or l2 <= 0:
            raise ValueError("--sklearn-check 只用在 LR，而且 λ 要大於 0")
        other = sklearn_val_auc(X, y, val, l2, pos_weight)
        results["sklearn_lr"] = other
        log(f"V6  scikit-learn val AUC {other:.4f}，差距 {abs(other - results[base]):.4f}（要小於 0.005）")
    return results


def main():
    parser = argparse.ArgumentParser(description="訓練 LR 或 MLP")
    parser.add_argument("--model", choices=["lr", "mlp"], required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--decay", type=float, default=0.7, help="每個 epoch 學習率乘上這個數")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--imbalance", choices=["downsample", "none", "weight"], default=DEFAULT_IMBALANCE)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--splits", nargs="+", default=["val"])
    parser.add_argument("--sklearn-check", action="store_true")
    args = parser.parse_args()

    needed = [f"{kind}_{s}.npy" for s in {"train", "val", *args.splits} for kind in ("X", "y", "group")]
    missing = sorted(n for n in needed if not (args.data / n).exists())
    if missing:
        raise SystemExit(f"{args.data} 缺少 {', '.join(missing)}，請先跑 python python/build.py")

    run(args.model, args.data, args.out, seeds=args.seeds, lr=args.lr, l2=args.l2,
        hidden=args.hidden, imbalance=args.imbalance, epochs=args.epochs,
        splits=args.splits, sklearn_check=args.sklearn_check, decay=args.decay)


if __name__ == "__main__":
    main()
