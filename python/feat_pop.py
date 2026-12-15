"""A：熱門度與時間特徵（規格書 3.4、5.2）。

讀 load.py 產生的 samples_{split}.parquet，在 data/processed/ 輸出：
  pop_{split}.npy         m × 5，float32，列順序同 samples，欄位順序見 build.POP_COLUMNS：
                          p̂、log(1＋n)、log(1＋出現時數)、時段 sin、時段 cos
  pop_counts_{split}.npy  m × 2，int32：n、c（Popularity 基準和 demo 用）
  pop_params.json         α、β

n、c、首次出現時間只看「嚴格早於」這次曝光的紀錄，同一秒的也不算。
三份資料接在一起累計，所以 val、test 看得到更早的 train，test 也看得到更早的 test。
新聞第一次出現時沒有更早的紀錄，出現時數目前先填 0（決策紀錄 D11）。

用法：python python/feat_pop.py [--check-leak]
--check-leak 用真資料做 V2：打亂某時間點之後的標籤，之前的特徵不能變。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from feat_content import ROOT

SPLITS = ("train", "val", "test")
DAY = 24 * 3600


def past_counts(news_idx, seconds, label):
    """每一列在「這個時間之前」的曝光數 n、點擊數 c、第一次出現到現在幾小時。"""
    order = np.lexsort((seconds, news_idx))  # 同一篇新聞排在一起，照時間由早到晚
    news, sec = news_idx[order], seconds[order]
    clicks_before = np.r_[0, np.cumsum(label[order], dtype=np.int64)]

    new_news = np.r_[True, news[1:] != news[:-1]]
    new_time = new_news | np.r_[True, sec[1:] != sec[:-1]]
    # 每一列所屬新聞的第一列，以及同一篇、同一秒的第一列
    news_start = np.flatnonzero(new_news)[np.cumsum(new_news) - 1]
    time_start = np.flatnonzero(new_time)[np.cumsum(new_time) - 1]

    n, c = np.empty(len(order), np.int32), np.empty(len(order), np.int32)
    hours = np.empty(len(order), np.float64)
    n[order] = time_start - news_start
    c[order] = clicks_before[time_start] - clicks_before[news_start]
    hours[order] = (sec - sec[news_start]) / 3600  # 第一次出現時剛好是 0
    return n, c, hours


def fit_beta(news_idx, label, min_views=20):
    """動差法：讓 Beta(α, β) 的平均和變異數等於各篇點擊率的平均和變異數。只用 train。"""
    views = np.bincount(news_idx)
    clicks = np.bincount(news_idx, weights=label)
    enough = views >= min_views
    rate = clicks[enough] / views[enough]
    mean, var = rate.mean(), rate.var()
    strength = mean * (1 - mean) / var - 1  # α + β
    return float(mean * strength), float((1 - mean) * strength)


def smooth(c, n, alpha, beta):
    return (c + alpha) / (n + alpha + beta)


def features(news_idx, seconds, label, alpha, beta):
    n, c, hours = past_counts(news_idx, seconds, label)
    angle = 2 * np.pi * (seconds % DAY) / DAY
    X = np.column_stack([smooth(c, n, alpha, beta), np.log1p(n), np.log1p(hours),
                         np.sin(angle), np.cos(angle)]).astype(np.float32)
    return X, np.column_stack([n, c])


def read_samples(data_dir):
    """三份接在一起。seconds 是從 1970 年起算的秒數，除以一天的餘數就是當天的時刻。"""
    parts = [pd.read_parquet(Path(data_dir) / f"samples_{s}.parquet",
                             columns=["news_idx", "label", "time"]) for s in SPLITS]
    sizes = [len(p) for p in parts]
    data = pd.concat(parts, ignore_index=True)
    seconds = data.time.to_numpy().astype("datetime64[s]").astype(np.int64)
    return data.news_idx.to_numpy(), seconds, data.label.to_numpy(), sizes


def build(data_dir):
    data_dir = Path(data_dir)
    news_idx, seconds, label, sizes = read_samples(data_dir)
    alpha, beta = fit_beta(news_idx[:sizes[0]], label[:sizes[0]])
    X, counts = features(news_idx, seconds, label, alpha, beta)

    (data_dir / "pop_params.json").write_text(json.dumps({"alpha": alpha, "beta": beta}, indent=1))
    end = np.cumsum(sizes)
    for split, a, b in zip(SPLITS, end - sizes, end):
        np.save(data_dir / f"pop_{split}.npy", X[a:b])
        np.save(data_dir / f"pop_counts_{split}.npy", counts[a:b])
    return alpha, beta, {s: X[a:b] for s, a, b in zip(SPLITS, end - sizes, end)}


def leak_check(news_idx, seconds, label, alpha, beta, cutoff, seed=42):
    """V2。回傳（cutoff 之前含當下有幾列變了, cutoff 之後有幾列變了）。

    前者一定要是 0；後者要大於 0，不然代表打亂沒有生效，檢查不算數。
    """
    later = np.flatnonzero(seconds > cutoff)
    shuffled = label.copy()
    shuffled[later] = np.random.default_rng(seed).permutation(label[later])
    before, _ = features(news_idx, seconds, label, alpha, beta)
    after, _ = features(news_idx, seconds, shuffled, alpha, beta)
    changed = (before != after).any(axis=1)
    return int(changed[seconds <= cutoff].sum()), int(changed[later].sum())


def main():
    parser = argparse.ArgumentParser(description="熱門度與時間特徵")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--check-leak", action="store_true")
    args = parser.parse_args()

    missing = [s for s in SPLITS if not (args.data / f"samples_{s}.parquet").exists()]
    if missing:
        raise SystemExit(f"{args.data} 缺少 samples（{', '.join(missing)}），請先跑 python python/load.py")

    alpha, beta, parts = build(args.data)
    print(f"α = {alpha:.3f}，β = {beta:.3f}（全新的新聞 p̂ = {alpha / (alpha + beta):.4f}）")
    for split, X in parts.items():
        print(f"pop_{split}.npy：{X.shape[0]} 列 × {X.shape[1]} 維，"
              f"第一次出現 {int((X[:, 1] == 0).sum())} 列")

    if args.check_leak:
        news_idx, seconds, label, _ = read_samples(args.data)
        for q in (0.25, 0.5, 0.75):
            cutoff = int(np.quantile(seconds, q))
            past, future = leak_check(news_idx, seconds, label, alpha, beta, cutoff)
            ok = past == 0 and future > 0
            print(f"V2 時間點 {np.datetime64(cutoff, 's')}：之前變了 {past} 列，之後變了 {future} 列  "
                  + ("通過" if ok else "沒通過"))
            if not ok:
                raise SystemExit("V2 沒通過，特徵可能偷看到未來")


if __name__ == "__main__":
    main()
