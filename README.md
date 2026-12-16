# 新聞動態牆排序：梯度提升與神經網路在 MIND 資料上的比較

資料科學導論期末專題｜第 3 組｜林蘇彥、林子翔（國立中央大學數學系）

用微軟公開的 [MIND-small](https://msnews.github.io/) 新聞點擊資料，預測使用者會不會點每一篇候選新聞，再依分數排序，模擬社群的動態牆。

> **目前狀態（2026-12-16）**：端到端第一版已可在 val 上跑通：`feat_content.py` → `load.py` → `feat_pop.py` → `build.py` → `baselines.py`、`models.py` → `evaluate.py`（都在 `python/`）。調參、E4 不平衡處理、消融、冷啟動、bootstrap、打亂標籤測試和 demo 尚未完成，目前沒有定案數字。測試在 `tests/`，每個檔直接用 `python` 執行。

## 研究問題

使用同一組特徵、同一份訓練資料時，神經網路（MLP）有沒有比梯度提升樹（LightGBM）好？在什麼情況下比較好？

## 方法

| 項目 | 內容 |
| :---- | :---- |
| 主要比較 | LightGBM、MLP（PyTorch） |
| 參考模型 | logistic regression、Naive Bayes |
| 基準 | Random、Popularity |
| 特徵 | 內容、使用者歷史、熱門度與時間（點擊率用 Beta–Binomial 平滑） |
| 指標 | AUC、MRR、nDCG@5/10、Hit Rate@5 |
| 實驗 | 模型比較、消融、冷啟動、類別不平衡處理 |

全部用 Python 實作。

```text
MIND-small
  → 讀檔、展開、時間切分
  → 特徵（內容、歷史、熱門度與時間）
  → LightGBM、MLP、參考模型與基準
  → 指標、圖表、demo（現場算分）
```

細節、介面格式與驗收標準見 [規格書.md](規格書.md)，決定的原因和進度見 [決策紀錄.md](決策紀錄.md)。

## 預計的目錄結構

```text
data/raw/         MIND-small 原始檔（不上傳）
data/processed/   特徵矩陣（不上傳）
python/           讀檔、特徵、模型、評分、demo
tests/            指標、資料洩漏、打亂標籤測試
results/          指標表與圖
```

## 環境

Python 3.13：numpy、pandas、scikit-learn、matplotlib、lightgbm、pyarrow、torch（CPU 版即可）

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
| 林子翔 | 資料、熱門度特徵、LightGBM、基準、評分、demo |
| 林蘇彥 | 內容與歷史特徵、LR、MLP、模型比較、消融 |

## 參考資料

- F. Wu et al., "MIND: A Large-scale Dataset for News Recommendation," ACL 2020.
- G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," NeurIPS 2017.
