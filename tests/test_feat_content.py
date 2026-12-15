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


if __name__ == "__main__":
    test_build()
    print("OK")
