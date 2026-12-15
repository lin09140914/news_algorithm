"""B：新聞層級的內容特徵（規格書 3.3、3.4、5.2）。

讀 train、dev 的 news.tsv，在 data/processed/ 輸出：
  news.csv         news_idx 與 news_id 的對照、類別、長度（A 的 load.py 也用這張表）
  categories.json  類別、子類別的詞彙表（只用 train 建，unknown 排在最後）
  news_vec.npy     標題向量 N × 50（TF-IDF → SVD，只用 train 的新聞 fit）

news_idx 的規則：train 的 news.tsv 依原順序從 0 編號，再接只出現在 dev 的新聞。

用法：python python/feat_content.py
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["news_id", "category", "subcategory", "title", "abstract",
           "url", "title_entities", "abstract_entities"]


def read_news(path):
    """只讀前五欄。關掉引號解析，空欄位保持空字串。"""
    return pd.read_csv(path, sep="\t", header=None, names=COLUMNS, usecols=range(5),
                       dtype=str, quoting=csv.QUOTE_NONE, keep_default_na=False,
                       encoding="utf-8")


def encode(values, vocab):
    """不在詞彙表裡的值編成 len(vocab)，也就是 unknown。"""
    index = {v: i for i, v in enumerate(vocab)}
    return values.map(index).fillna(len(vocab)).astype(int)


def title_vectors(train_titles, all_titles, dim=50, min_df=2, seed=42):
    """TF-IDF 和 SVD 只看 train_titles，再套用到全部標題。"""
    tfidf = TfidfVectorizer(stop_words="english", min_df=min_df, sublinear_tf=True)
    svd = TruncatedSVD(n_components=dim, random_state=seed)
    svd.fit(tfidf.fit_transform(train_titles))
    return svd.transform(tfidf.transform(all_titles)).astype(np.float32)


def build(train_tsv, dev_tsv, out_dir, dim=50, min_df=2):
    train = read_news(train_tsv)
    news = pd.concat([train, read_news(dev_tsv)], ignore_index=True)
    news = news.drop_duplicates("news_id").reset_index(drop=True)  # 保留 train 的那一筆

    vocab = {c: sorted(set(train[c])) for c in ("category", "subcategory")}
    table = pd.DataFrame({
        "news_idx": news.index,
        "news_id": news.news_id,
        "category": news.category,
        "subcategory": news.subcategory,
        "cat_idx": encode(news.category, vocab["category"]),
        "sub_idx": encode(news.subcategory, vocab["subcategory"]),
        "title_len": news.title.str.split().str.len(),        # 字數
        "abstract_len": news.abstract.str.split().str.len(),  # 沒有摘要是 0
    })
    vectors = title_vectors(train.title, news.title, dim=dim, min_df=min_df)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "news.csv", index=False, encoding="utf-8")
    (out / "categories.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(out / "news_vec.npy", vectors)
    return table, vocab, vectors


def main():
    parser = argparse.ArgumentParser(description="建立新聞層級的內容特徵")
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args()

    paths = [args.raw / split / "news.tsv" for split in ("train", "dev")]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit("找不到資料檔，請先下載 MIND-small（見 README）：\n" + "\n".join(missing))

    table, vocab, vectors = build(*paths, args.out)
    zero = int((np.abs(vectors).sum(axis=1) == 0).sum())
    print(f"新聞 {len(table)} 篇，類別 {len(vocab['category'])} 種（K = {len(vocab['category']) + 1}），"
          f"子類別 {len(vocab['subcategory'])} 種")
    print(f"標題向量 {vectors.shape}，全零向量 {zero} 篇")
    print(f"輸出到 {args.out}")


if __name__ == "__main__":
    main()
