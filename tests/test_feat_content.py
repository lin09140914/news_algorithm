"""feat_content 的測試，用幾筆假新聞，不需要 MIND 資料。

用法：python tests/test_feat_content.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import feat_content  # noqa: E402

TRAIN = [
    ("N1", "sports", "nba", "Lakers win the final game", "A great game"),
    ("N2", "sports", "nba", 'The "final" game preview', ""),
    ("N3", "news", "election", "Election results announced today", "Votes counted"),
    ("N4", "news", "election", "Election day results", "More votes"),
]
DEV = [
    ("N1", "sports", "nba", "Lakers win the final game", "A great game"),  # 和 train 重複
    ("N5", "food", "recipes", "Quick pumpkin soup", "Easy dinner"),        # 全新的類別和字
    ("N6", "sports", "nba", "Lakers game tonight", "Preview"),
]


def write_tsv(path, rows):
    lines = ["\t".join(r + ("url", "[]", "[]")) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_build():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_tsv(tmp / "train.tsv", TRAIN)
        write_tsv(tmp / "dev.tsv", DEV)
        table, vocab, vectors = feat_content.build(
            tmp / "train.tsv", tmp / "dev.tsv", tmp / "out", dim=3, min_df=1)

        # train 依原順序，dev 才有的接在後面，重複的只留一筆
        assert list(table.news_id) == ["N1", "N2", "N3", "N4", "N5", "N6"]
        assert list(table.news_idx) == list(range(6))

        # 詞彙表只來自 train；沒見過的類別是 unknown
        assert vocab["category"] == ["news", "sports"]
        assert table.cat_idx[4] == 2

        # 引號不會吃掉欄位；沒有摘要的長度是 0
        assert table.title_len[1] == 4
        assert table.abstract_len[1] == 0

        # 向量列順序同 news_idx；標題裡沒有任何 train 的字就是全零
        assert vectors.shape == (6, 3) and vectors.dtype == np.float32
        assert np.all(vectors[4] == 0)
        assert np.any(vectors[5] != 0)

        assert np.array_equal(np.load(tmp / "out" / "news_vec.npy"), vectors)

        # 改掉 dev 的內容，train 新聞的向量不能跟著變
        write_tsv(tmp / "dev2.tsv", [("N9", "food", "recipes", "Lakers Lakers soup", "")])
        _, _, other = feat_content.build(
            tmp / "train.tsv", tmp / "dev2.tsv", tmp / "out2", dim=3, min_df=1)
        assert np.allclose(vectors[:4], other[:4])


def test_history_features():
    import pandas as pd

    vocab = {"category": ["news", "sports"], "subcategory": ["election", "nba"]}
    # 新聞 0、1 是體育，2 是政治，3 是沒見過的類別而且向量全零
    news = pd.DataFrame({"cat_idx": [1, 1, 0, 2], "sub_idx": [1, 1, 0, 2],
                         "title_len": [5, 4, 3, 2], "abstract_len": [1, 0, 2, 2]})
    vectors = np.array([[2, 0], [1, 1], [0, 3], [0, 0]], np.float32)
    hist = [[0, 2], [], [3] + [2] * 50]  # 一般、沒有歷史、超過 50 篇

    stats = feat_content.history_stats(hist, news, vectors, vocab)
    X = feat_content.sample_features([0, 0, 1, 2, 2], [1, 3, 0, 2, 3], stats,
                                     news, vectors, vocab, chunk=2)
    names = [c["name"] for c in feat_content.feature_columns(vocab, dim=2)]
    col = lambda name: X[:, names.index(name)]
    K = len(vocab["category"]) + 1
    assert X.shape == (5, len(names)) == (5, 2 * K + 2 + 6) and X.dtype == np.float32
    assert not np.isnan(X).any()

    # 候選 1 對歷史 [0, 2]：兩個 cosine 都是 1/sqrt(2)
    assert np.isclose(col("title_sim")[0], 1 / np.sqrt(2))
    assert col("cand_cat_share")[0] == 0.5 and col("cand_sub_share")[0] == 0.5
    # 候選 3 是 unknown：占比和相似度都是 0
    assert col("cand_cat_share")[1] == 0 and col("title_sim")[1] == 0

    # 沒有歷史：歷史特徵全部是 0
    history = [i for i, c in enumerate(feat_content.feature_columns(vocab, 2)) if c["group"] == "history"]
    assert np.all(X[2, history] == 0)

    # 超過 50 篇：相似度只看最後 50 篇（全是新聞 2），篇數和分布看全部 51 篇
    assert np.isclose(col("title_sim")[3], 1.0)
    assert np.isclose(col("hist_log_count")[3], np.log1p(51))
    assert np.isclose(col("hist_cat_unknown")[3], 1 / 51)


if __name__ == "__main__":
    test_build()
    test_history_features()
    print("OK")
