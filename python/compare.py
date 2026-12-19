"""A：E3 冷啟動分組，以及 LightGBM 與 MLP 差距的 bootstrap 信賴區間（規格書 5.7）。

讀 results/scores/scores_{model}_{split}.npy，和 data/processed/ 的 y、group、samples、hist，輸出
  results/coldstart_{split}.csv   每個歷史長度分組 × 每個模型的指標，附曝光數
  results/bootstrap_{split}.csv   LightGBM − MLP 的差距和 95% 信賴區間（全部曝光，和各分組）

有多個 seed 的模型（mlp_s42 等）先對每次曝光的指標取平均，名稱變成 mlp。

用法：python python/compare.py --split test
"""
import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import METRICS, per_impression
from feat_content import ROOT

GROUPS = ["0", "1-5", "6-20", ">20"]


def history_group(length):
    """歷史篇數 → 分組編號（GROUPS 的位置）。"""
    return np.digitize(length, [1, 6, 21])


def merge_seeds(scores, y, group):
    """{分數檔名: 分數} → {模型名: 每次曝光的指標}。同模型不同 seed 的指標取平均。"""
    families = {}
    for name, score in sorted(scores.items()):
        family = re.sub(r"_s\d+$", "", name)
        families.setdefault(family, []).append(per_impression(y, score, group))
    return {name: sum(tables) / len(tables) for name, tables in families.items()}


def coldstart(metrics, hist_group):
    """hist_group[k] 是 imp_idx = k 的分組編號。"""
    rows = []
    for name, table in metrics.items():
        g = hist_group[table.index]
        for k, label in enumerate(GROUPS):
            part = table[g == k]
            rows.append({"history": label, "impressions": len(part), "model": name, **part.mean()})
    return pd.DataFrame(rows).sort_values(["history", "model"], kind="stable",
                                          key=lambda c: c.map(GROUPS.index) if c.name == "history" else c)


def bootstrap(diff, user, rounds=2000, seed=42):
    """diff 是每次曝光的差距（曝光 × 指標），user 是每次曝光的使用者編號。

    同一個人的曝光彼此相關，所以每輪抽的是人：抽中幾次，他全部的曝光就算幾次。
    回傳（平均差距、2.5 百分位、97.5 百分位）。
    """
    diff = np.asarray(diff, np.float64)
    _, uid = np.unique(user, return_inverse=True)
    n = uid.max() + 1
    count = np.bincount(uid)
    total = np.column_stack([np.bincount(uid, weights=d) for d in diff.T])
    rng = np.random.default_rng(seed)
    means = np.empty((rounds, diff.shape[1]))
    for r in range(rounds):
        times = np.bincount(rng.integers(n, size=n), minlength=n)
        means[r] = times @ total / (times @ count)
    low, high = np.percentile(means, [2.5, 97.5], axis=0)
    return diff.mean(axis=0), low, high


def compare_pair(metrics, a, b, hist_group, users, rounds=2000):
    diff = metrics[a] - metrics[b]
    g, user = hist_group[diff.index], users[diff.index]
    rows = []
    for label, mask in [("all", np.ones(len(diff), bool))] + [(s, g == k) for k, s in enumerate(GROUPS)]:
        if not mask.any():
            continue
        mean, low, high = bootstrap(diff[mask], user[mask], rounds)
        for i, m in enumerate(METRICS):
            rows.append({"history": label, "metric": m, "diff": mean[i], "low": low[i], "high": high[i],
                         "impressions": int(mask.sum()), "users": len(np.unique(user[mask]))})
    return pd.DataFrame(rows)


def run(data_dir, out_dir, split, rounds=2000):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    prefix, suffix = "scores_", f"_{split}.npy"
    files = sorted((out_dir / "scores").glob(f"{prefix}*{suffix}"))
    if not files:
        raise SystemExit(f"{out_dir / 'scores'} 沒有 {prefix}*{suffix}，請先訓練模型")
    y, group = (np.load(data_dir / f"{k}_{split}.npy") for k in ("y", "group"))
    metrics = merge_seeds({f.name[len(prefix):-len(suffix)]: np.load(f) for f in files}, y, group)

    with open(data_dir / f"hist_{split}.pkl", "rb") as f:
        hist_group = history_group(np.array([len(h) for h in pickle.load(f)]))
    samples = pd.read_parquet(data_dir / f"samples_{split}.parquet", columns=["imp_idx", "user_id"])
    users = samples.drop_duplicates("imp_idx").sort_values("imp_idx").user_id.astype(str).to_numpy()

    cold = coldstart(metrics, hist_group)
    cold.to_csv(out_dir / f"coldstart_{split}.csv", index=False, float_format="%.6f")
    boot = None
    if {"lgbm", "mlp"} <= set(metrics):
        boot = compare_pair(metrics, "lgbm", "mlp", hist_group, users, rounds)
        boot.to_csv(out_dir / f"bootstrap_{split}.csv", index=False, float_format="%.6f")
    return cold, boot


def main():
    parser = argparse.ArgumentParser(description="冷啟動分組和 bootstrap")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--rounds", type=int, default=2000)
    args = parser.parse_args()

    cold, boot = run(args.data, args.out, args.split, args.rounds)
    print(cold.to_string(index=False, float_format="%.4f"))
    if boot is None:
        print("\n沒有同時有 lgbm 和 mlp 的分數，跳過 bootstrap")
    else:
        print("\nLightGBM − MLP（正的表示 LightGBM 較好；區間不含 0 才算有差）")
        print(boot.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
