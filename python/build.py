"""B：合併兩人的特徵，以及訓練用的下採樣（規格書 5.2、5.5）。

讀 data/processed/ 裡的
  news.csv、categories.json、news_vec.npy                  （B，feat_content.py）
  samples_{split}.parquet、hist_{split}.pkl、pop_{split}.npy  （A）
輸出
  X_{split}.npy      m × d，float32，未標準化，全部的列（不下採樣）
  y_{split}.npy、group_{split}.npy
  columns.json       欄位名稱、順序、所屬特徵組

用法：python python/build.py [--splits train val test]
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from feat_content import ROOT, feature_columns, history_stats, sample_features

# pop_{split}.npy 的欄位順序（A 輸出時照這個順序）
POP_COLUMNS = ["pop_ctr", "pop_log_views", "pop_log_age_hours", "hour_sin", "hour_cos"]


def all_columns(vocab, dim=50):
    return feature_columns(vocab, dim) + [{"name": n, "group": "popularity"} for n in POP_COLUMNS]


def downsample(y, group, ratio=4, seed=42):
    """回傳訓練要用的列號（遞增）。只用在 train，所有模型都呼叫這個函式。

    每次曝光保留全部點擊，每個點擊抽 ratio 個未點擊；未點擊不夠就全留。
    """
    y, group = np.asarray(y), np.asarray(group)
    key = np.random.default_rng(seed).random(len(y))
    order = np.lexsort((key, y, group))  # 依曝光排，同一曝光內未點擊在前且順序隨機
    g, label = group[order], y[order]
    new_group = np.r_[True, g[1:] != g[:-1]]
    gid = np.cumsum(new_group) - 1
    clicks = np.bincount(gid, weights=label)
    rank = np.arange(len(y)) - np.flatnonzero(new_group)[gid]
    keep = (label == 1) | (rank < ratio * clicks[gid])
    return np.sort(order[keep])


def check_inputs(split, samples, hist, pop, n_news):
    """A 的檔案格式不對就直接停下來，不要默默合併出錯位的特徵。"""
    def require(ok, message):
        if not ok:
            raise ValueError(f"[{split}] {message}")

    missing = {"imp_idx", "news_idx", "label"} - set(samples.columns)
    require(not missing, f"samples 缺欄位：{sorted(missing)}")
    imp, cand, y = (samples[c].to_numpy() for c in ("imp_idx", "news_idx", "label"))
    require(len(samples) > 0, "samples 是空的")
    blocks = 1 + int((imp[1:] != imp[:-1]).sum())
    require(blocks == len(np.unique(imp)), "同一次曝光的列沒有連在一起")
    require(imp.min() == 0 and imp.max() == len(hist) - 1 and blocks == len(hist),
            f"imp_idx 要是 0 到 {len(hist) - 1} 而且每個都有列（hist 有 {len(hist)} 筆）")
    require(cand.min() >= 0 and cand.max() < n_news, "news_idx 超出 news.csv 的範圍")
    require(np.isin(y, [0, 1]).all(), "label 只能是 0 或 1")
    require(pop.shape == (len(samples), len(POP_COLUMNS)),
            f"pop 形狀是 {pop.shape}，應為 ({len(samples)}, {len(POP_COLUMNS)})")
    require(np.isfinite(pop).all(), "pop 裡有 NaN 或無限大")


def build_split(data_dir, split, news, vectors, vocab, chunk=500_000):
    data_dir = Path(data_dir)
    samples = pd.read_parquet(data_dir / f"samples_{split}.parquet")
    with open(data_dir / f"hist_{split}.pkl", "rb") as f:
        hist = pickle.load(f)
    pop = np.load(data_dir / f"pop_{split}.npy")
    check_inputs(split, samples, hist, pop, len(news))

    imp = samples.imp_idx.to_numpy()
    cand = samples.news_idx.to_numpy()
    stats = history_stats(hist, news, vectors, vocab)
    width = len(all_columns(vocab, vectors.shape[1]))
    split_at = width - len(POP_COLUMNS)

    # 直接寫到磁碟，train 全部列大約 2 GB，不整個放在記憶體
    out = np.lib.format.open_memmap(data_dir / f"X_{split}.npy", mode="w+",
                                    dtype=np.float32, shape=(len(samples), width))
    for start in range(0, len(samples), chunk):
        rows = slice(start, start + chunk)
        out[rows, :split_at] = sample_features(imp[rows], cand[rows], stats, news, vectors, vocab)
        out[rows, split_at:] = pop[rows]
    out.flush()
    shape = out.shape
    del out

    np.save(data_dir / f"y_{split}.npy", samples.label.to_numpy(np.int8))
    np.save(data_dir / f"group_{split}.npy", imp.astype(np.int32))
    return shape


def build(data_dir, splits=("train", "val", "test"), chunk=500_000):
    data_dir = Path(data_dir)
    news = pd.read_csv(data_dir / "news.csv")
    vectors = np.load(data_dir / "news_vec.npy")
    vocab = json.loads((data_dir / "categories.json").read_text(encoding="utf-8"))
    if not (len(news) == len(vectors) and (news.news_idx == np.arange(len(news))).all()):
        raise ValueError("news.csv 和 news_vec.npy 對不上，請重跑 feat_content.py")

    shapes = {s: build_split(data_dir, s, news, vectors, vocab, chunk) for s in splits}
    (data_dir / "columns.json").write_text(
        json.dumps(all_columns(vocab, vectors.shape[1]), ensure_ascii=False, indent=1),
        encoding="utf-8")
    return shapes


def main():
    parser = argparse.ArgumentParser(description="合併特徵，輸出 X、y、group")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    needed = [("news.csv", "B"), ("news_vec.npy", "B"), ("categories.json", "B")]
    for s in args.splits:
        needed += [(f"samples_{s}.parquet", "A"), (f"hist_{s}.pkl", "A"), (f"pop_{s}.npy", "A")]
    missing = [f"  {name}（{who} 產生）" for name, who in needed if not (args.data / name).exists()]
    if missing:
        raise SystemExit(f"{args.data} 缺少檔案：\n" + "\n".join(missing))

    for split, shape in build(args.data, args.splits).items():
        print(f"X_{split}.npy：{shape[0]} 列 × {shape[1]} 維")


if __name__ == "__main__":
    main()
