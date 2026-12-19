"""B：E2 消融的 MLP 部分（規格書 5.7）。

每次拿掉 columns.json 的一組特徵（content、history、popularity），用調參選出的最佳組合、
3 個 seed 重新訓練，輸出
  results/scores/ablation/scores_mlp_no_{group}_s{seed}_{split}.npy
  results/ablation_mlp_{split}.csv   每一組拿掉之後的指標（3 個 seed 平均；另有標準差）

跟 A 的 ablation.py（LightGBM）一樣：參數不重新調，所以看到的是「少了這組特徵」的影響。
標準化的平均和標準差只用留下來的欄位、只用 train 算。val AUC 最高的 epoch 當作最後的模型（D14）。
完整特徵的 MLP 用 models.py 跑（--lr 0.05 --l2 1e-3 --hidden 64 --seeds 42 43 44）。

用法：python python/ablation_nn.py --splits val test
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import models
from build import downsample
from evaluate import METRICS, evaluate
from feat_content import ROOT

BEST = {"lr": 0.05, "l2": 1e-3, "hidden": 64}


def run(data_dir, out_dir, splits=("val",), seeds=(42, 43, 44), epochs=20,
        imbalance=models.DEFAULT_IMBALANCE, params=BEST, log=print):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    folder = out_dir / "scores" / "ablation"
    folder.mkdir(parents=True, exist_ok=True)
    columns = json.loads((data_dir / "columns.json").read_text(encoding="utf-8"))
    groups = np.array([c["group"] for c in columns])
    X_all = np.load(data_dir / "X_train.npy", mmap_mode="r")
    if X_all.shape[1] != len(groups):
        raise ValueError(f"X 有 {X_all.shape[1]} 欄，columns.json 有 {len(groups)} 欄")
    y = np.load(data_dir / "y_train.npy")
    rows = None  # None 表示用全部的列
    if imbalance == "downsample":
        rows = downsample(y, np.load(data_dir / "group_train.npy"))  # 和其他模型同一批列
        y = y[rows]
    y = y.astype(np.float32)
    pos_weight = float((y == 0).sum() / (y == 1).sum()) if imbalance == "weight" else 1.0
    y_val, group_val = (np.load(data_dir / f"{k}_val.npy") for k in ("y", "group"))
    X_val_raw = np.load(data_dir / "X_val.npy", mmap_mode="r")
    labels = {s: tuple(np.load(data_dir / f"{k}_{s}.npy") for k in ("y", "group")) for s in splits}

    per_seed = {s: {} for s in splits}  # split -> {(group, seed): 指標}
    for removed in dict.fromkeys(groups):
        keep = np.flatnonzero(groups != removed)
        log(f"拿掉 {removed}：剩 {len(keep)} 欄")
        mean, std = _scaler(X_all, keep)
        X = np.asarray(X_all[:, keep])
        X = models.standardize(X if rows is None else X[rows], mean, std)
        val = (models.standardize(np.asarray(X_val_raw[:, keep]), mean, std), y_val, group_val)
        for seed in seeds:
            torch.manual_seed(seed)
            model = models.make_model("mlp", X.shape[1], params["hidden"])
            auc, _ = models.train(model, X, y, val, seed, lr=params["lr"], l2=params["l2"],
                                  epochs=epochs, pos_weight=pos_weight, log=lambda *_: None)
            log(f"  seed {seed}：val AUC {auc:.4f}")
            for split in splits:
                raw = np.load(data_dir / f"X_{split}.npy", mmap_mode="r")
                score = models.forward(model, models.standardize(np.asarray(raw[:, keep]), mean, std))
                np.save(folder / f"scores_mlp_no_{removed}_s{seed}_{split}.npy", score)
                per_seed[split][(removed, seed)] = evaluate(*labels[split][:1], score, labels[split][1])
        del X, val

    tables = {}
    for split in splits:
        rows_out = {}
        for removed in dict.fromkeys(groups):
            both = pd.DataFrame([per_seed[split][(removed, s)] for s in seeds])
            rows_out[f"mlp_no_{removed}"] = both.mean()
            rows_out[f"mlp_no_{removed}_std"] = both.std()
        tables[split] = pd.DataFrame(rows_out).T[METRICS].rename_axis("model")
        tables[split].to_csv(out_dir / f"ablation_mlp_{split}.csv", float_format="%.6f")
    return tables


def _scaler(X_all, keep, chunk=500_000):
    """只用留下來的欄位算 train 的平均和標準差（一次只讀一段，不整份複製）。算法同 models.fit_scaler。"""
    total = np.zeros(len(keep))
    square = np.zeros(len(keep))
    for start in range(0, len(X_all), chunk):
        part = np.asarray(X_all[start:start + chunk][:, keep], np.float64)
        total += part.sum(axis=0)
        square += (part ** 2).sum(axis=0)
    mean = total / len(X_all)
    std = np.sqrt(np.maximum(square / len(X_all) - mean ** 2, 0))
    std[std < 1e-6] = 1
    return mean.astype(np.float32), std.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="MLP 消融")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--splits", nargs="+", default=["val"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    needed = [f"{k}_{s}.npy" for s in sorted({"train", "val", *args.splits}) for k in ("X", "y", "group")]
    missing = [n for n in needed + ["columns.json"] if not (args.data / n).exists()]
    if missing:
        raise SystemExit(f"{args.data} 缺少 {', '.join(missing)}，請先跑 python python/build.py")
    for split, table in run(args.data, args.out, args.splits, tuple(args.seeds)).items():
        print(f"\n{split}\n{table.to_string(float_format='%.4f')}")


if __name__ == "__main__":
    main()
