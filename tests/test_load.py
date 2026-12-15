"""load.py 的測試，用幾筆假紀錄，不需要 MIND 資料。

用法：python tests/test_load.py
"""
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import build  # noqa: E402
import feat_content  # noqa: E402
import load  # noqa: E402

NEWS = [(f"N{i}", "sports", "nba", f"Lakers game number{i % 2}", "text") for i in range(1, 5)]
# 故意不照時間排；11/13 深夜和 11/14 凌晨用來檢查切分的邊界
TRAIN = [
    ("1", "U1", "11/14/2019 12:00:00 AM", "N3 N1 N1", "N2-0 N4-1"),
    ("2", "U2", "11/13/2019 11:59:59 PM", "", "N1-1 N2-0 N3-0"),
    ("3", "U1", "11/9/2019 1:05:00 PM", "N2", "N4-0 N1-1"),
]
DEV = [("1", "U3", "11/15/2019 8:00:00 AM", "N5", "N5-1 N1-0")]


def write_raw(raw, train=TRAIN, dev=DEV):
    for split, rows, news in (("train", train, NEWS),
                              ("dev", dev, NEWS[:1] + [("N5", "food", "soup", "Soup", "")])):
        (raw / split).mkdir(parents=True, exist_ok=True)
        (raw / split / "behaviors.tsv").write_text(
            "\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
        (raw / split / "news.tsv").write_text(
            "\n".join("\t".join(r + ("url", "[]", "[]")) for r in news) + "\n", encoding="utf-8")


def read(out, split):
    with open(out / f"hist_{split}.pkl", "rb") as f:
        return pd.read_parquet(out / f"samples_{split}.parquet"), pickle.load(f)


def test_load():
    with tempfile.TemporaryDirectory() as tmp:
        raw, out = Path(tmp) / "raw", Path(tmp) / "out"
        write_raw(raw)
        feat_content.build(raw / "train" / "news.tsv", raw / "dev" / "news.tsv", out, dim=2, min_df=1)
        summary, totals = load.build(raw, out)

        # 11/13 23:59:59 屬於 train，11/14 00:00:00（12 AM）屬於 val；順序同原檔
        samples, hist = read(out, "train")
        assert list(samples.imp_idx) == [0, 0, 0, 1, 1]
        assert list(samples.news_idx) == [0, 1, 2, 3, 0]
        assert list(samples.label) == [1, 0, 0, 0, 1]
        assert list(samples.user_id) == ["U2"] * 3 + ["U1"] * 2
        assert samples.time[0] == pd.Timestamp("2019-11-13 23:59:59")
        assert samples.time[3] == pd.Timestamp("2019-11-09 13:05:00")
        assert hist == [[], [1]]

        # 歷史保留原順序和重複；imp_idx 重新從 0 開始
        samples, hist = read(out, "val")
        assert list(samples.imp_idx) == [0, 0] and hist == [[2, 0, 0]]

        # 只出現在 dev 的新聞接在 train 後面
        samples, hist = read(out, "test")
        assert list(samples.news_idx) == [4, 0] and hist == [[4]]

        assert totals == {"使用者": 3, "新聞": 5, "曝光": 4, "點擊": 4}
        assert [summary["train"][k] for k in ("歷史 0", "1–5", "6–20", ">20")] == [1, 1, 0, 0]

        # B 的 build.py 讀得進去（熱門度先用 0 代替）
        for split, rows in (("train", 5), ("val", 2), ("test", 2)):
            np.save(out / f"pop_{split}.npy", np.zeros((rows, 5), np.float32))
        shapes = build.build(out)
        assert [shapes[s][0] for s in ("train", "val", "test")] == [5, 2, 2]


def test_bad_inputs():
    with tempfile.TemporaryDirectory() as tmp:
        raw, out = Path(tmp) / "raw", Path(tmp) / "out"
        write_raw(raw)
        feat_content.build(raw / "train" / "news.tsv", raw / "dev" / "news.tsv", out, dim=2, min_df=1)

        def fails(error, **rows):
            write_raw(raw, **rows)
            try:
                load.build(raw, out)
            except error:
                return
            raise AssertionError(f"應該要出現 {error.__name__}")

        fails(KeyError, dev=[("1", "U3", "11/15/2019 8:00:00 AM", "", "N99-1")])       # 沒有這篇新聞
        fails(ValueError, dev=[("1", "U3", "11/15/2019 8:00:00 AM", "", "N1-2")])      # 標籤不是 0、1
        fails(ValueError, dev=[("1", "U3", "11/14/2019 12:00:00 AM", "", "N1-1")])     # 和 val 重疊


if __name__ == "__main__":
    test_load()
    test_bad_inputs()
    print("OK")
