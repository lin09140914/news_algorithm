"""build.py 的測試，A 的檔案用假資料代替。

用法：python tests/test_build.py
"""
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import build  # noqa: E402

VOCAB = {"category": ["news", "sports"], "subcategory": ["election", "nba"]}


def write_fake(d):
    """照規格書 5.2 的格式寫一份很小的假資料：3 次曝光、7 列。"""
    pd.DataFrame({"news_idx": range(4), "news_id": ["N1", "N2", "N3", "N4"],
                  "cat_idx": [1, 1, 0, 2], "sub_idx": [1, 1, 0, 2],
                  "title_len": [5, 4, 3, 2], "abstract_len": [1, 0, 2, 2]}
                 ).to_csv(d / "news.csv", index=False)
    np.save(d / "news_vec.npy", np.array([[2, 0], [1, 1], [0, 3], [0, 0]], np.float32))
    (d / "categories.json").write_text(json.dumps(VOCAB), encoding="utf-8")

    samples = pd.DataFrame({"imp_idx": [0, 0, 0, 1, 1, 2, 2], "news_idx": [1, 2, 3, 0, 2, 1, 3],
                            "label": [1, 0, 0, 0, 1, 1, 0], "time": pd.Timestamp("2019-11-14")})
    samples.to_parquet(d / "samples_val.parquet")
    with open(d / "hist_val.pkl", "wb") as f:
        pickle.dump([[0, 2], [], [1]], f)
    pop = np.arange(35, dtype=np.float32).reshape(7, 5)
    np.save(d / "pop_val.npy", pop)
    return samples, pop


def test_build():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        samples, pop = write_fake(d)
        build.build(d, ["val"], chunk=3)  # 故意分批，檢查批次之間沒有錯位

        X = np.load(d / "X_val.npy")
        cols = json.loads((d / "columns.json").read_text(encoding="utf-8"))
        names = [c["name"] for c in cols]
        assert X.shape == (7, len(names)) and X.dtype == np.float32 and np.isfinite(X).all()
        assert np.array_equal(X[:, -5:], pop) and names[-5:] == build.POP_COLUMNS
        assert [c["group"] for c in cols][-5:] == ["popularity"] * 5
        assert np.array_equal(np.load(d / "y_val.npy"), samples.label)
        assert np.array_equal(np.load(d / "group_val.npy"), samples.imp_idx)

        # 每一列對到的是自己的候選新聞和自己那次曝光的歷史
        assert list(X[:, names.index("title_len")]) == [4, 3, 2, 5, 3, 4, 2]
        count = X[:, names.index("hist_log_count")]
        assert np.allclose(count, np.log1p([2, 2, 2, 0, 0, 1, 1]))


def test_bad_inputs():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        samples, pop = write_fake(d)

        def fails(expected):
            try:
                build.build(d, ["val"])
            except ValueError as e:
                assert expected in str(e), str(e)
                return
            raise AssertionError(f"應該要因為「{expected}」失敗")

        samples.iloc[[0, 3, 1, 2, 4, 5, 6]].to_parquet(d / "samples_val.parquet")
        fails("沒有連在一起")
        samples.to_parquet(d / "samples_val.parquet")
        np.save(d / "pop_val.npy", pop[:6])
        fails("pop 形狀")
        np.save(d / "pop_val.npy", pop)
        with open(d / "hist_val.pkl", "wb") as f:
            pickle.dump([[0], []], f)  # 少一次曝光
        fails("imp_idx")


def test_downsample():
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(200), 30)
    y = (rng.random(len(group)) < 0.05).astype(np.int8)
    y[group == 0] = 0                      # 沒有點擊的曝光：整次不取
    y[group == 1] = np.r_[[1] * 10, [0] * 20]  # 未點擊不夠 4 倍：全留

    rows = build.downsample(y, group)
    assert np.all(np.diff(rows) > 0)
    assert np.array_equal(rows, build.downsample(y, group))        # 同 seed 同結果
    assert not np.array_equal(rows, build.downsample(y, group, seed=7))

    kept = np.zeros(len(y), bool)
    kept[rows] = True
    assert kept[y == 1].all()                                       # 點擊全留
    for g in range(200):
        m = group == g
        clicks = y[m].sum()
        assert (kept[m] & (y[m] == 0)).sum() == min(4 * clicks, m.sum() - clicks)


if __name__ == "__main__":
    test_build()
    test_bad_inputs()
    test_downsample()
    print("OK")
