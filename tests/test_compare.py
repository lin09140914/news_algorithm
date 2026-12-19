"""compare.py、ablation.py、shuffle_test.py 的測試，用假資料。

用法：python tests/test_compare.py
"""
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import ablation  # noqa: E402
import compare  # noqa: E402
import shuffle_test  # noqa: E402
from evaluate import METRICS, per_impression  # noqa: E402

quiet = lambda *_: None


def test_groups():
    assert compare.history_group(np.array([0, 1, 5, 6, 20, 21, 300])).tolist() == [0, 1, 1, 2, 2, 3, 3]


def test_merge_seeds():
    rng = np.random.default_rng(0)
    y, group = np.tile([1, 0, 0, 0], 50), np.repeat(np.arange(50), 4)
    a, b = rng.random(200), rng.random(200)
    merged = compare.merge_seeds({"mlp_s42": a, "mlp_s43": b, "lgbm": a}, y, group)
    assert set(merged) == {"mlp", "lgbm"}
    expected = (per_impression(y, a, group) + per_impression(y, b, group)) / 2
    assert np.allclose(merged["mlp"], expected)


def test_bootstrap():
    rng = np.random.default_rng(1)
    # 每人 1 次曝光：和平均數的標準誤公式一致
    diff = rng.normal(0.02, 0.3, size=(4000, 1))
    mean, low, high = compare.bootstrap(diff, np.arange(4000))
    se = diff.std() / np.sqrt(4000)
    assert np.isclose(mean[0], diff.mean())
    assert abs((high - low)[0] - 2 * 1.96 * se) < 0.15 * 2 * 1.96 * se
    # 同一人的 10 次曝光完全一樣：有效樣本只有人數，區間要寬約 sqrt(10) 倍
    same = np.repeat(rng.normal(0, 0.3, size=(400, 1)), 10, axis=0)
    _, lo_user, hi_user = compare.bootstrap(same, np.repeat(np.arange(400), 10))
    _, lo_row, hi_row = compare.bootstrap(same, np.arange(4000))
    assert 2.5 < ((hi_user - lo_user) / (hi_row - lo_row))[0] < 4


def test_shuffle_within():
    group = np.repeat(np.arange(300), 10)
    y = (np.arange(3000) % 10 < 2).astype(np.int8)
    out = shuffle_test.shuffle_within(y, group, 0)
    assert not np.array_equal(out, y)
    assert (np.bincount(group, weights=out) == 2).all()  # 每次曝光的點擊數不變
    assert abs(out.reshape(300, 10).mean(axis=0) - 0.2).max() < 0.1  # 點擊不再集中在前兩個位置
    assert np.array_equal(out, shuffle_test.shuffle_within(y, group, 0))


def test_balanced_weight():
    y, group = np.array([1, 0, 0, 1, 1, 0, 0]), np.array([0, 0, 0, 1, 1, 2, 2])
    assert shuffle_test.balanced_weight(y, group).tolist() == [2, 1, 1, 0, 0, 0, 0]


def write_data(d):
    rng = np.random.default_rng(2)
    for split, n in (("train", 2000), ("val", 400), ("test", 400)):
        X = rng.normal(size=(n * 10, 3)).astype(np.float32)
        p = 1 / (1 + np.exp(-(2 * X[:, 0] + 0.5 * X[:, 1] - 2)))  # 第 0 欄最重要，第 2 欄沒用
        y = (rng.random(len(X)) < p).astype(np.int8)
        group = np.repeat(np.arange(n), 10).astype(np.int32)
        for k, v in (("X", X), ("y", y), ("group", group)):
            np.save(d / f"{k}_{split}.npy", v)
        pd.DataFrame({"imp_idx": group, "user_id": pd.Categorical([f"U{i // 2}" for i in group])}
                     ).to_parquet(d / f"samples_{split}.parquet")
        with open(d / f"hist_{split}.pkl", "wb") as f:
            pickle.dump([[0] * (k % 30) for k in range(n)], f)
    (d / "columns.json").write_text(json.dumps(
        [{"name": g, "group": g} for g in ("content", "history", "popularity")]), encoding="utf-8")


def test_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        d, out = Path(tmp), Path(tmp) / "results"
        write_data(d)
        tables = ablation.run(d, out, ("val", "test"), log=quiet, min_leaf=50)
        auc = tables["test"].auc
        assert auc["lgbm_no_content"] < auc["lgbm_no_history"] < auc["lgbm_no_popularity"] + 0.01

        table = shuffle_test.run(d, out, fraction=0.5, seeds=range(20), rounds=30, min_leaf=50, log=quiet)
        auc = table.set_index(["weight", "seed"]).auc
        assert auc["spec", "normal"] > 0.8 and auc["balanced", "normal"] > 0.8
        # 假資料裡點擊多的曝光 x0 也偏高，打亂後仍學得到；balanced 拿掉曝光之間的差異才回到 0.5
        assert auc["spec"].drop("normal").mean() > 0.6
        assert abs(auc["balanced"].drop("normal").mean() - 0.5) < 0.12

        (out / "scores").mkdir(exist_ok=True)
        X = np.load(d / "X_test.npy")
        np.save(out / "scores" / "scores_lgbm_test.npy", 2 * X[:, 0] + 0.5 * X[:, 1])
        for s in (42, 43):
            np.save(out / "scores" / f"scores_mlp_s{s}_test.npy", X[:, 1])
        cold, boot = compare.run(d, out, "test", rounds=200)
        counts = cold[cold.model == "mlp"].set_index("history").impressions
        assert list(counts.index) == compare.GROUPS
        assert counts.sum() == len(per_impression(np.load(d / "y_test.npy"), X[:, 0], np.load(d / "group_test.npy")))
        row = boot[(boot.history == "all") & (boot.metric == "auc")].iloc[0]
        assert 0 < row.low < row["diff"] < row.high
        kept = per_impression(np.load(d / "y_test.npy"), X[:, 0], np.load(d / "group_test.npy")).index
        assert len(boot) == 5 * len(METRICS)
        assert row.users == len(np.unique(kept // 2))  # 每人 2 次曝光，全部同標籤的曝光會跳過


if __name__ == "__main__":
    test_groups()
    test_merge_seeds()
    test_bootstrap()
    test_shuffle_within()
    test_balanced_weight()
    test_end_to_end()
    print("OK")
