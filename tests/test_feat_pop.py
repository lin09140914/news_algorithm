"""feat_pop.py 的測試，用假資料，不需要 MIND。

用法：python tests/test_feat_pop.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import feat_pop  # noqa: E402

HOUR = 3600


def test_by_hand():
    # 新聞 7：9 點出現兩次（同一秒）、10 點、14 點；新聞 3 只出現一次。列故意不照時間排
    news = np.array([7, 3, 7, 7, 7])
    seconds = np.array([14, 10, 9, 10, 9]) * HOUR
    label = np.array([0, 1, 1, 1, 0])
    n, c, hours = feat_pop.past_counts(news, seconds, label)
    assert list(n) == [3, 0, 0, 2, 0]      # 同一秒的兩次互相看不到
    assert list(c) == [2, 0, 0, 1, 0]      # 自己這次有沒有點不算在內
    assert list(hours) == [5, 0, 0, 1, 0]  # 第一次出現是 0


def test_smooth():
    assert np.isclose(feat_pop.smooth(1, 2, 2, 48), 3 / 52)  # V4

    # 從已知的 Beta(2, 48) 產生資料，估回來要接近
    rng = np.random.default_rng(0)
    rate = rng.beta(2, 48, 3000)
    news = np.repeat(np.arange(3000), 2000)
    label = (rng.random(len(news)) < rate[news]).astype(np.int8)
    alpha, beta = feat_pop.fit_beta(news, label)
    assert abs(alpha - 2) < 0.2 and abs(beta - 48) < 5

    # 曝光不到 20 次的新聞不參與估計
    few = np.r_[news, np.full(19, 3000)], np.r_[label, np.ones(19, np.int8)]
    assert feat_pop.fit_beta(*few) == (alpha, beta)


def fake(rows=400):
    """時間只有 40 種，所以有很多同一秒的列。"""
    rng = np.random.default_rng(1)
    return rng.integers(0, 12, rows), rng.integers(0, 40, rows) * 1800, (rng.random(rows) < 0.3).astype(np.int8)


def test_same_as_slow_version():
    """照定義一列一列慢慢算，結果要完全一樣。"""
    news, seconds, label = fake()
    n, c, hours = feat_pop.past_counts(news, seconds, label)
    for i in range(len(news)):
        past = (news == news[i]) & (seconds < seconds[i])
        assert n[i] == past.sum() and c[i] == label[past].sum()
        assert hours[i] == ((seconds[i] - seconds[past].min()) / HOUR if past.any() else 0)


def test_no_leak():
    """V2：打亂之後的標籤，之前（含當下）的特徵完全不變。"""
    news, seconds, label = fake()
    for cutoff in (5 * 1800, 20 * 1800, 35 * 1800):
        past, future = feat_pop.leak_check(news, seconds, label, 2, 48, cutoff)
        assert past == 0 and future > 0


def test_build():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        rng = np.random.default_rng(2)
        for split, day in (("train", 13), ("val", 14), ("test", 15)):
            pd.DataFrame({"news_idx": rng.integers(0, 5, 300).astype(np.int32),
                          "label": (rng.random(300) < 0.2).astype(np.int8),
                          "time": pd.Timestamp(2019, 11, day, 6)}).to_parquet(d / f"samples_{split}.parquet")
        alpha, beta, _ = feat_pop.build(d)
        train = pd.read_parquet(d / "samples_train.parquet")
        assert (alpha, beta) == feat_pop.fit_beta(train.news_idx.to_numpy(), train.label.to_numpy())

        X = {s: np.load(d / f"pop_{s}.npy") for s in feat_pop.SPLITS}
        assert all(x.shape == (300, 5) and x.dtype == np.float32 for x in X.values())
        # train 全在同一秒，彼此看不到；val 看得到全部 train；test 再加上 val
        assert (X["train"][:, 1] == 0).all()
        views = np.bincount(train.news_idx)
        val = pd.read_parquet(d / "samples_val.parquet")
        assert np.allclose(X["val"][:, 1], np.log1p(views[val.news_idx]))
        assert np.load(d / "pop_counts_test.npy")[:, 0].sum() > np.load(d / "pop_counts_val.npy")[:, 0].sum()
        assert np.allclose(X["val"][:, 2], np.log1p(24))        # 隔一天
        assert np.allclose(X["val"][:, 3:], [1, 0], atol=1e-6)  # 早上 6 點在四分之一圈


if __name__ == "__main__":
    test_by_hand()
    test_smooth()
    test_same_as_slow_version()
    test_no_leak()
    test_build()
    print("OK")
