"""A：讀 behaviors.tsv、展開成一列一組（曝光, 候選新聞）、照日期切分（規格書 3.1–3.3、5.2）。

先跑過 feat_content.py，data/processed/ 要有 news.csv（news_idx 只看這張表，不自己編號）。

在 data/processed/ 輸出，split 是 train、val、test：
  samples_{split}.parquet   imp_idx、news_idx、label、time、user_id
  hist_{split}.pkl          list of list，第 k 個是 imp_idx = k 的歷史 news_idx，保留原順序

pickle 檔只讀自己電腦產生的，不要開別人傳來的（pickle 可以夾帶程式碼）。

切分：官方訓練集的最後一天是 val，其餘是 train；官方驗證集是 test。
imp_idx 每個 split 各自從 0 編號，順序同原檔。

用法：python python/load.py
"""
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from feat_content import ROOT

COLUMNS = ["impression_id", "user_id", "time", "history", "impressions"]
TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"
# V1：MIND-small 的公開統計（規格書 3.1）
EXPECTED = {"使用者": 94_057, "新聞": 65_238, "曝光": 230_117, "點擊": 347_727}


def read_behaviors(path):
    """關掉引號解析，沒有歷史的保持空字串。"""
    df = pd.read_csv(path, sep="\t", header=None, names=COLUMNS, dtype=str,
                     quoting=csv.QUOTE_NONE, keep_default_na=False, encoding="utf-8")
    df["time"] = pd.to_datetime(df.time, format=TIME_FORMAT)
    return df


def split_by_day(official_train, official_dev):
    day = official_train.time.dt.normalize()
    is_val = day == day.max()
    return {"train": official_train[~is_val], "val": official_train[is_val], "test": official_dev}


def expand(df, index):
    """一份 behaviors → (samples, hist)。index 是 news_id → news_idx 的 dict。

    候選新聞的格式是 N123-1（點了）或 N456-0（沒點）。查不到的 news_id 會直接報 KeyError。
    """
    hist = [[index[n] for n in h.split()] for h in df.history]

    cand = [c.split() for c in df.impressions]
    count = np.fromiter((len(c) for c in cand), np.int64, len(cand))
    total = int(count.sum())
    news_idx = np.fromiter((index[t[:-2]] for c in cand for t in c), np.int32, total)
    mark = [t[-2:] for c in cand for t in c]
    if not set(mark) <= {"-0", "-1"}:
        raise ValueError("候選新聞的結尾應該是 -0 或 -1")

    row = np.repeat(np.arange(len(df)), count)
    samples = pd.DataFrame({
        "imp_idx": row.astype(np.int32),
        "news_idx": news_idx,
        "label": np.fromiter((m == "-1" for m in mark), np.int8, total),
        "time": df.time.to_numpy()[row],
        "user_id": pd.Categorical(df.user_id).take(row),
    })
    return samples, hist


def build(raw_dir, out_dir):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    news = pd.read_csv(out_dir / "news.csv", usecols=["news_idx", "news_id"])
    index = dict(zip(news.news_id, news.news_idx))
    parts = split_by_day(read_behaviors(raw_dir / "train" / "behaviors.tsv"),
                         read_behaviors(raw_dir / "dev" / "behaviors.tsv"))

    # 切分是照時間往後切的，前一份一定要比後一份早
    for a, b in (("train", "val"), ("val", "test")):
        if not parts[a].time.max() < parts[b].time.min():
            raise ValueError(f"{a} 和 {b} 的時間重疊")

    users, clicks, summary = set(), 0, {}
    for split, df in parts.items():
        samples, hist = expand(df, index)
        samples.to_parquet(out_dir / f"samples_{split}.parquet", index=False)
        with open(out_dir / f"hist_{split}.pkl", "wb") as f:
            pickle.dump(hist, f)

        length = np.array([len(h) for h in hist])
        groups = np.bincount(np.digitize(length, [1, 6, 21]), minlength=4)
        summary[split] = {
            "日期": f"{df.time.min():%m/%d}–{df.time.max():%m/%d}",
            "曝光": len(df), "列數": len(samples), "使用者": df.user_id.nunique(),
            "點擊率": round(float(samples.label.mean()), 4),
            "歷史 0": groups[0], "1–5": groups[1], "6–20": groups[2], ">20": groups[3],
        }
        users |= set(df.user_id)
        clicks += int(samples.label.sum())

    totals = {"使用者": len(users), "新聞": len(news),
              "曝光": sum(len(df) for df in parts.values()), "點擊": clicks}
    return summary, totals


def main():
    parser = argparse.ArgumentParser(description="讀 behaviors.tsv，展開並切分")
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()

    paths = [args.raw / split / "behaviors.tsv" for split in ("train", "dev")]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit("找不到資料檔，請先下載 MIND-small（見 README）：\n" + "\n".join(missing))
    if not (args.out / "news.csv").exists():
        raise SystemExit(f"{args.out} 沒有 news.csv，請先跑 python python/feat_content.py")

    summary, totals = build(args.raw, args.out)
    print(pd.DataFrame(summary).to_string())
    print("\nV1 和公開統計核對：")
    for name, expected in EXPECTED.items():
        mark = "相符" if totals[name] == expected else f"不符，應為 {expected}"
        print(f"  {name} {totals[name]}  {mark}")
    print(f"輸出到 {args.out}")
    if totals != EXPECTED:
        raise SystemExit("V1 沒通過，先找出原因再往下做")


if __name__ == "__main__":
    main()
