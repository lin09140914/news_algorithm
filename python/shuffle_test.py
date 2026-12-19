"""A：V13 打亂標籤測試，LightGBM（規格書 6.1）。

在每次曝光內打亂 train 的點擊標籤，重新訓練，看 test AUC 是不是掉回 0.5 附近。
用 10% 的訓練曝光，特徵不重算，test 標籤不打亂。另外用同一批資料、沒打亂的標籤訓練一次當對照。

固定訓練 --rounds 棵樹，不看 val 提早停止：val 的標籤是真的，拿它挑樹數等於偷偷放進正確答案。

跑兩種權重：
  spec      規格書的做法，點擊列乘同一個權重
  balanced  讓每次曝光的點擊和未點擊總權重相等
打亂只消除同一次曝光內的訊號，每次曝光的點擊率沒有變。如果某個特徵在點擊率高的曝光裡普遍偏高，
模型還是學得到它，spec 的 AUC 就可能不是 0.5。balanced 拿掉這種曝光之間的訊號，用來分辨原因。

輸出 results/shuffle_lgbm.csv（每種權重每個 seed 一列，seed 欄是 normal 的是對照）

用法：python python/shuffle_test.py
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from baselines import in_chunks
from feat_content import ROOT
from models import group_auc


def shuffle_within(y, group, seed):
    """每次曝光內隨機重排標籤，點擊數不變。同一次曝光的列要連在一起。"""
    order = np.lexsort((np.random.default_rng(seed).random(len(y)), group))
    out = np.empty_like(y)
    out[np.argsort(group, kind="stable")] = y[order]
    return out


def balanced_weight(y, group):
    """每次曝光的點擊總權重 = 未點擊總權重；全部同標籤的曝光權重是 0。"""
    _, gid = np.unique(group, return_inverse=True)
    pos = np.bincount(gid, weights=y)
    neg = np.bincount(gid) - pos
    ratio = np.divide(neg, pos, out=np.zeros_like(neg), where=pos > 0)
    return np.where(y == 1, ratio[gid], (pos > 0)[gid])


def run(data_dir, out_dir, split="test", fraction=0.1, seeds=range(10), rounds=849,
        num_leaves=15, lr=0.1, min_leaf=500, log=print):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    group = np.load(data_dir / "group_train.npy")
    impressions = np.unique(group)
    chosen = np.random.default_rng(42).choice(impressions, max(1, int(len(impressions) * fraction)),
                                              replace=False)
    rows = np.flatnonzero(np.isin(group, chosen))
    X = np.load(data_dir / "X_train.npy", mmap_mode="r")[rows]
    y, group = np.load(data_dir / "y_train.npy")[rows], group[rows]
    X_test = np.load(data_dir / f"X_{split}.npy", mmap_mode="r")
    y_test, group_test = (np.load(data_dir / f"{k}_{split}.npy") for k in ("y", "group"))
    log(f"訓練 {len(y)} 列，{len(chosen)} 次曝光")

    results = []
    for mode in ("spec", "balanced"):
        for seed in ["normal", *seeds]:
            label = y if seed == "normal" else shuffle_within(y, group, seed)
            weight = (np.where(label == 1, (y == 0).sum() / (y == 1).sum(), 1.0) if mode == "spec"
                      else balanced_weight(label, group))
            params = {"objective": "binary", "num_leaves": num_leaves, "learning_rate": lr,
                      "min_data_in_leaf": min_leaf, "seed": 42 if seed == "normal" else seed,
                      "deterministic": True, "force_row_wise": True, "verbosity": -1}
            model = lgb.train(params, lgb.Dataset(X, label, weight=weight), num_boost_round=rounds)
            auc = group_auc(y_test, in_chunks(model.predict, X_test), group_test)
            log(f"  {mode} {seed}：{split} AUC {auc:.4f}")
            results.append({"weight": mode, "seed": seed, "auc": auc})
    table = pd.DataFrame(results)
    table.to_csv(out_dir / "shuffle_lgbm.csv", index=False, float_format="%.6f")
    return table


def main():
    parser = argparse.ArgumentParser(description="LightGBM 打亂標籤測試")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--rounds", type=int, default=849, help="和正式模型的棵數相同")
    args = parser.parse_args()

    table = run(args.data, args.out, fraction=args.fraction, rounds=args.rounds)
    for mode, part in table.groupby("weight", sort=False):
        shuffled, normal = part.auc.iloc[1:], part.auc.iloc[0]
        ok = abs(shuffled.mean() - 0.5) <= 0.03 and shuffled.mean() < normal
        print(f"V13 {mode}  打亂後平均 {shuffled.mean():.4f}（標準差 {shuffled.std():.4f}），"
              f"沒打亂 {normal:.4f}：{'通過' if ok else '沒通過'}")


if __name__ == "__main__":
    main()
