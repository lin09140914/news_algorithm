"""evaluate.py 的測試，用假資料。

用法：python tests/test_evaluate.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import ndcg_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import evaluate  # noqa: E402


def test_by_hand():
    # V3：5 篇、唯一點擊排第 2
    m = evaluate.evaluate([0, 1, 0, 0, 0], [5, 4, 3, 2, 1], [0] * 5)
    assert np.allclose(m, [0.75, 0.5, 1 / np.log2(3), 1 / np.log2(3), 1])

    # 7 篇、點擊排第 1 和第 6：第 6 名只算進 nDCG@10
    m = evaluate.evaluate([1, 0, 0, 0, 0, 1, 0], [7, 6, 5, 4, 3, 2, 1], [0] * 7)
    ideal = 1 + 1 / np.log2(3)
    assert np.allclose(m, [6 / 10, (1 + 1 / 6) / 2, 1 / ideal, (1 + 1 / np.log2(7)) / ideal, 1])


def test_same_as_sklearn():
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(300), rng.integers(2, 30, 300))
    y = (rng.random(len(group)) < 0.2).astype(int)
    score = rng.normal(size=len(group))
    mix = rng.permutation(len(group))  # 列的順序不影響結果
    result = evaluate.per_impression(y[mix], score[mix], group[mix])

    valid = [g for g in range(300) if 0 < y[group == g].mean() < 1]
    assert list(result.index) == valid  # 全部同標籤的曝光跳過
    for g in valid:
        a, b = y[group == g], score[group == g]
        rank = (-b).argsort().argsort() + 1
        expected = [roc_auc_score(a, b), np.mean(1 / rank[a == 1]), ndcg_score([a], [b], k=5),
                    ndcg_score([a], [b], k=10), rank[a == 1].min() <= 5]
        assert np.allclose(result.loc[g], expected)


def test_ties():
    """點擊都放在最前面、分數全部一樣：不可以因為排在前面就得高分。"""
    n = 4000
    y, group = np.tile([1] + [0] * 19, n), np.repeat(np.arange(n), 20)
    m = evaluate.evaluate(y, np.zeros(len(y)), group)
    assert m.auc == 0.5
    assert abs(m.hit5 - 5 / 20) < 0.03
    assert np.array_equal(m, evaluate.evaluate(y, np.zeros(len(y)), group))  # 同 seed 同結果


def test_bad_inputs_and_table():
    for y, score in (([0, 1], [0.5, np.nan]), ([0, 1], [0.5])):
        try:
            evaluate.per_impression(y, score, [0, 0])
        except ValueError:
            continue
        raise AssertionError("應該要報錯")

    y, group = [0, 1, 0], [0, 0, 0]
    t = evaluate.table({"lr": [1, 2, 3], "mlp_s42": [1, 3, 2], "mlp_s43": [3, 1, 2]}, y, group)
    assert list(t.index) == ["lr", "mlp_s42", "mlp_s43", "mlp_mean", "mlp_std"]
    assert list(t.auc[:4]) == [0.5, 1, 0, 0.5]


if __name__ == "__main__":
    test_by_hand()
    test_same_as_sklearn()
    test_ties()
    test_bad_inputs_and_table()
    print("OK")
