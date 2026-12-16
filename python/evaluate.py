"""A：評分程式，兩人共用（規格書 5.6）。

讀 results/scores/scores_{model}_{split}.npy，和 data/processed/ 的 y、group，
印出指標表並存成 results/metrics_{split}.csv。

每次曝光分開算再平均；全部同標籤的曝光跳過。同分時：
  AUC                     算一半（和 models.group_auc 相同）
  MRR、nDCG、Hit Rate     用固定 seed 打散，不照原始順序

用法：python python/evaluate.py --split val
在程式裡用：per_impression(y, score, group) 回傳每次曝光的指標，冷啟動和 bootstrap 都用它。
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from feat_content import ROOT

METRICS = ["auc", "mrr", "ndcg5", "ndcg10", "hit5"]


def per_impression(y, score, group, seed=42):
    """每次曝光一列，index 是 imp_idx，欄位是 METRICS。"""
    y, score, group = np.asarray(y, np.float64), np.asarray(score, np.float64), np.asarray(group)
    if not len(y) == len(score) == len(group):
        raise ValueError(f"長度不同：y {len(y)}、score {len(score)}、group {len(group)}")
    if not np.isfinite(score).all():
        raise ValueError("分數裡有 NaN 或無限大")

    key = np.random.default_rng(seed).random(len(y))
    order = np.lexsort((key, -score, group))  # 同一次曝光內，分數高的在前
    g, s, label = group[order], score[order], y[order]
    new_group = np.r_[True, g[1:] != g[:-1]]
    start = np.flatnonzero(new_group)
    gid = np.cumsum(new_group) - 1
    rank = np.arange(len(y)) - start[gid] + 1  # 名次，從 1 開始

    def total(values):
        return np.bincount(gid, weights=values, minlength=len(start))

    pos = total(label)
    neg = total(1 - label)
    ok = (pos > 0) & (neg > 0)
    pos, neg = pos[ok], neg[ok]

    # AUC：同分的列都用平均名次，等於算一半
    new_tie = new_group | np.r_[True, s[1:] != s[:-1]]
    tie_start = np.flatnonzero(new_tie)
    tie_end = np.r_[tie_start[1:], len(y)] - 1
    mean_rank = ((tie_start + tie_end) / 2)[np.cumsum(new_tie) - 1] - start[gid] + 1
    # 每個點擊後面排了幾個未點擊
    beaten = pos * (pos + 1) / 2 + pos * neg - total(mean_rank * label)[ok]
    out = {"auc": beaten / (pos * neg)}

    out["mrr"] = total(label / rank)[ok] / pos  # MIND 官方算法：所有點擊的 1/名次取平均
    gain = 1 / np.log2(rank + 1)
    for k in (5, 10):
        best = np.r_[0, np.cumsum(1 / np.log2(np.arange(1, k + 1) + 1))]  # 有 p 個點擊時的理想 DCG
        out[f"ndcg{k}"] = total(label * gain * (rank <= k))[ok] / best[np.minimum(pos, k).astype(int)]
    out["hit5"] = (total(label * (rank <= 5))[ok] > 0).astype(float)
    return pd.DataFrame(out, index=pd.Index(g[start][ok], name="imp_idx"))[METRICS]


def evaluate(y, score, group, seed=42):
    return per_impression(y, score, group, seed).mean()


def table(scores, y, group):
    """scores 是 {模型名: 分數}。有多個 seed 的模型（mlp_s42 等）另外加平均和標準差。"""
    rows = {name: evaluate(y, s, group) for name, s in sorted(scores.items())}
    families = {}
    for name in list(rows):
        match = re.fullmatch(r"(.+)_s\d+", name)
        if match:
            families.setdefault(match[1], []).append(rows[name])
    for name, results in families.items():
        if len(results) > 1:
            both = pd.DataFrame(results)
            rows[f"{name}_mean"], rows[f"{name}_std"] = both.mean(), both.std()
    return pd.DataFrame(rows).T.rename_axis("model")


def main():
    parser = argparse.ArgumentParser(description="算所有分數檔的指標")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    prefix, suffix = "scores_", f"_{args.split}.npy"
    files = sorted((args.out / "scores").glob(f"{prefix}*{suffix}"))
    if not files:
        raise SystemExit(f"{args.out / 'scores'} 沒有 {prefix}*{suffix}，請先訓練模型")
    y = np.load(args.data / f"y_{args.split}.npy")
    group = np.load(args.data / f"group_{args.split}.npy")

    result = table({f.name[len(prefix):-len(suffix)]: np.load(f) for f in files}, y, group)
    result.to_csv(args.out / f"metrics_{args.split}.csv", float_format="%.6f")
    print(result.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
