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


def unit_rows(vectors):
    """每列除以自己的長度；全零列保持全零。"""
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, norm, out=np.zeros_like(vectors), where=norm > 0)


def history_stats(hist, news, vectors, vocab, last=50):
    """每次曝光算一次的歷史統計。hist[k] 是 imp_idx = k 的歷史 news_idx 清單。

    篇數和類別分布看全部歷史；平均向量只取最近 last 篇。沒有歷史就全部是 0。
    """
    n = len(hist)
    count = np.fromiter((len(h) for h in hist), np.int64, n)
    owner = np.repeat(np.arange(n), count)
    items = np.fromiter((i for h in hist for i in h), np.int64, count.sum())

    def distribution(column, width):
        ids = news[column].to_numpy()[items]
        table = np.bincount(owner * width + ids, minlength=n * width).reshape(n, width)
        return (table / np.maximum(count, 1)[:, None]).astype(np.float32)

    unit = unit_rows(vectors)
    mean_vec = np.zeros((n, vectors.shape[1]), np.float32)
    for k, h in enumerate(hist):
        if len(h):
            mean_vec[k] = unit[h[-last:]].mean(axis=0)

    return {
        "log_count": np.log1p(count).astype(np.float32),
        "cat_dist": distribution("cat_idx", len(vocab["category"]) + 1),
        "sub_dist": distribution("sub_idx", len(vocab["subcategory"]) + 1),
        "mean_vec": mean_vec,
    }


def feature_columns(vocab, dim=50):
    """sample_features 的欄位名稱和所屬特徵組，順序一致（消融實驗用）。"""
    cats = list(vocab["category"]) + ["unknown"]
    content = ([f"cat_{c}" for c in cats] + [f"title_vec_{i:02d}" for i in range(dim)]
               + ["title_len", "abstract_len"])
    history = (["hist_log_count"] + [f"hist_cat_{c}" for c in cats]
               + ["cand_cat_share", "cand_sub_share", "title_sim"])
    return ([{"name": c, "group": "content"} for c in content]
            + [{"name": c, "group": "history"} for c in history])


def sample_features(imp_idx, news_idx, stats, news, vectors, vocab, chunk=500_000):
    """每一列（曝光, 候選新聞）的內容和歷史特徵，float32、未標準化。

    imp_idx、news_idx 可以只給一部分列（例如下採樣之後），省記憶體。
    """
    imp_idx, news_idx = np.asarray(imp_idx), np.asarray(news_idx)
    n_cat = len(vocab["category"]) + 1
    cat = news.cat_idx.to_numpy()
    sub = news.sub_idx.to_numpy()
    lengths = news[["title_len", "abstract_len"]].to_numpy(np.float32)
    unit = unit_rows(vectors)
    one_hot = np.eye(n_cat, dtype=np.float32)

    width = len(feature_columns(vocab, vectors.shape[1]))
    out = np.empty((len(imp_idx), width), np.float32)
    for start in range(0, len(imp_idx), chunk):
        i = imp_idx[start:start + chunk]
        j = news_idx[start:start + chunk]
        # unknown 類別混了不同的新類別，算占比沒有意義，填 0
        cat_share = np.where(cat[j] < n_cat - 1, stats["cat_dist"][i, cat[j]], 0)
        sub_share = np.where(sub[j] < len(vocab["subcategory"]), stats["sub_dist"][i, sub[j]], 0)
        # 和歷史每一篇的 cosine 取平均 = 單位向量和平均單位向量的內積
        sim = np.einsum("nd,nd->n", unit[j], stats["mean_vec"][i])
        out[start:start + chunk] = np.column_stack([
            one_hot[cat[j]], vectors[j], lengths[j],
            stats["log_count"][i], stats["cat_dist"][i], cat_share, sub_share, sim,
        ])
    return out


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
