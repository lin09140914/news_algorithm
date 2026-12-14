# 新聞動態牆推薦：logistic regression 與神經網路的比較

資料科學導論期末專題｜第 3 組｜林蘇彥、林子翔（國立中央大學數學系）

用微軟公開的 [MIND-small](https://msnews.github.io/) 新聞點擊資料，預測使用者會不會點每一篇候選新聞，再依分數排序，模擬社群的動態牆。

> **目前狀態（2026-12-14）**：只有規格書與本說明，程式尚未撰寫。

## 研究問題

使用同一組特徵、同一份訓練資料時，非線性的 MLP 比線性的 logistic regression 好多少？

## 方法

| 項目 | 內容 |
| :---- | :---- |
| 自己實作（C++ Eigen） | cosine 相似度、logistic regression、2 層 MLP |
| 對照模型 | Random、Popularity、Naive Bayes、LightGBM |
| 特徵 | 內容、使用者歷史、熱門度與時間（點擊率用 Beta–Binomial 平滑） |
| 指標 | AUC、MRR、nDCG@5/10、Hit Rate@5 |
| 實驗 | 模型比較、消融、冷啟動、類別不平衡處理 |

```text
MIND-small
  → [Python]    讀檔、切分、特徵、TF-IDF＋SVD
  → [C++ Eigen] 相似度、標準化、訓練 LR / MLP、現場算分
  → [Python]    排序、指標、圖表、demo
```

細節、介面格式與驗收標準見 [規格書.md](規格書.md)。

## 預計的目錄結構

```text
data/raw/         MIND-small 原始檔（不上傳）
data/processed/   矩陣檔（不上傳）
python/           讀檔、特徵、對照模型、評分、demo
cpp/              Eigen 實作
tests/            指標與資料洩漏測試
results/          指標表與圖
```

## 環境

- Python 3.13：numpy、pandas、scikit-learn、matplotlib、lightgbm
- C++17、Eigen 3.4、CMake

## 資料

從 [MIND 官方網站](https://msnews.github.io/) 下載 MIND-small 的訓練集與驗證集，解壓到：

```text
data/raw/train/   behaviors.tsv、news.tsv
data/raw/dev/     behaviors.tsv、news.tsv
```

資料有自己的使用條款，本 repo 不收錄任何資料檔。

## 分工（暫定）

| 成員 | 負責 |
| :---- | :---- |
| 林子翔 | 資料、特徵、評估、demo（Python） |
| 林蘇彥 | 相似度、模型、實驗（C++ Eigen） |

## 參考資料

- F. Wu et al., "MIND: A Large-scale Dataset for News Recommendation," ACL 2020.
- G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," NeurIPS 2017.
