"""B：V13 打亂標籤測試，LR 和 MLP（規格書 6.1、決策紀錄 D15）。

在每次曝光內打亂 train 的點擊標籤，重新訓練，看 test AUC 是不是掉回 0.5 附近。
做法和 A 的 shuffle_test.py（LightGBM）相同：用同一批 10% 的訓練曝光，特徵不重算，test 標籤不打亂，
另外用沒打亂的標籤訓練一次當對照。

固定跑滿 epochs 個 epoch、用最後一次的權重，不看 val：val 的標籤是真的，拿來挑 epoch 等於放進正確答案。

兩種權重：
  spec      類別權重（沒點擊數 ÷ 點擊數）
  balanced  讓每次曝光的點擊和未點擊總權重相等
LR、MLP 的參數是調參選出的最佳組合（results/tuning_lr.csv、tuning_mlp.csv）。

輸出 results/shuffle_nn.csv（每個模型、每種權重、每個 seed 一列；seed 欄是 normal 的是對照）

用法：python python/shuffle_nn.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import models
from feat_content import ROOT
from shuffle_test import balanced_weight, shuffle_within

CONFIGS = {
    "lr": {"lr": 0.1, "l2": 1e-4, "hidden": 0},
    "mlp": {"lr": 0.05, "l2": 1e-3, "hidden": 64},
}


def run(data_dir, out_dir, split="test", fraction=0.1, seeds=range(10), epochs=20,
        configs=CONFIGS, log=print):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    group_all = np.load(data_dir / "group_train.npy")
    impressions = np.unique(group_all)
    chosen = np.random.default_rng(42).choice(impressions, max(1, int(len(impressions) * fraction)),
                                              replace=False)  # 和 shuffle_test.py 同一批曝光
    rows = np.flatnonzero(np.isin(group_all, chosen))

    X_all = np.load(data_dir / "X_train.npy", mmap_mode="r")
    mean, std = models.fit_scaler(X_all)
    X = models.standardize(X_all[rows], mean, std)
    y, group = np.load(data_dir / "y_train.npy")[rows], group_all[rows]
    X_test = models.standardize(np.load(data_dir / f"X_{split}.npy", mmap_mode="r"), mean, std)
    y_test, group_test = (np.load(data_dir / f"{k}_{split}.npy") for k in ("y", "group"))
    log(f"訓練 {len(y)} 列，{len(chosen)} 次曝光")

    results = []
    for kind, cfg in configs.items():
        for mode in ("spec", "balanced"):
            for seed in ["normal", *seeds]:
                label = y if seed == "normal" else shuffle_within(y, group, seed)
                torch_seed = 42 if seed == "normal" else seed
                torch.manual_seed(torch_seed)
                model = models.make_model(kind, X.shape[1], cfg["hidden"] or 64)
                kwargs = ({"pos_weight": float((y == 0).sum() / (y == 1).sum())} if mode == "spec"
                          else {"weight": balanced_weight(label, group)})
                models.train(model, X, label.astype(np.float32), None, torch_seed, lr=cfg["lr"],
                             l2=cfg["l2"], epochs=epochs, log=lambda *_: None, **kwargs)
                auc = models.group_auc(y_test, models.forward(model, X_test), group_test)
                log(f"  {kind} {mode} {seed}：{split} AUC {auc:.4f}")
                results.append({"model": kind, "weight": mode, "seed": seed, "auc": auc})
    table = pd.DataFrame(results)
    table.to_csv(out_dir / "shuffle_nn.csv", index=False, float_format="%.6f")
    return table


def verdicts(table):
    """每個（模型, 權重）一列：打亂後平均、標準差、沒打亂、是否通過。"""
    rows = []
    for (kind, mode), part in table.groupby(["model", "weight"], sort=False):
        shuffled, normal = part.auc.iloc[1:], part.auc.iloc[0]
        rows.append({"model": kind, "weight": mode, "shuffled_mean": shuffled.mean(),
                     "shuffled_std": shuffled.std(), "normal": normal,
                     "pass": bool(abs(shuffled.mean() - 0.5) <= 0.03 and shuffled.mean() < normal)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="LR、MLP 打亂標籤測試")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=10, help="打亂的次數（seed 0 到 N-1）")
    args = parser.parse_args()

    needed = [f"{k}_{s}.npy" for s in ("train", "test") for k in ("X", "y", "group")]
    missing = [n for n in needed if not (args.data / n).exists()]
    if missing:
        raise SystemExit(f"{args.data} 缺少 {', '.join(missing)}，請先跑 python python/build.py --splits train val test")
    table = run(args.data, args.out, fraction=args.fraction, seeds=range(args.seeds), epochs=args.epochs)
    print(verdicts(table).to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
