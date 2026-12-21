# 新聞動態牆排序：梯度提升與神經網路在 MIND 資料上的比較

資料科學導論期末專題｜第 3 組｜林蘇彥、林子翔（國立中央大學數學系）

用微軟公開的 [MIND-small](https://msnews.github.io/) 新聞點擊資料，預測使用者會不會點每一篇候選新聞，再依分數排序，模擬社群的動態牆。

> **目前狀態（2026-12-21）**：實驗已全部完成，數字定案。程式在 `python/`，測試在 `tests/`，結果表和圖在 `results/`。

## 研究問題

使用同一組特徵、同一份訓練資料時，神經網路（MLP）有沒有比梯度提升樹（LightGBM）好？在什麼情況下比較好？

## 主要結果

測試集（11/15，73,152 次曝光）：

| 模型 | AUC | nDCG@5 | Hit@5 |
| :---- | :---- | :---- | :---- |
| **LightGBM** | **0.6989** | **0.3829** | **0.6114** |
| MLP（3 個 seed 平均） | 0.6949 | 0.3720 | 0.5991 |
| Logistic regression | 0.6823 | 0.3707 | 0.5902 |
| Popularity | 0.5780 | 0.2908 | 0.4933 |
| Naive Bayes | 0.5762 | 0.2854 | 0.4857 |
| Random | 0.5002 | 0.2239 | 0.3885 |

- LightGBM 比 MLP 高，AUC 差 0.0040（以使用者重抽的 95% 信賴區間 0.0029–0.0051），差距小但不是雜訊。
- 消融：拿掉「熱門度與時間」AUC 掉最多（LightGBM 0.064、MLP 0.088），其次是「使用者歷史」，「內容」最小。
- 冷啟動：測試集上 LightGBM 對少歷史使用者領先較多，但驗證集沒有重現，所以不下結論。
- 打亂標籤檢查：用每次曝光等權的版本，LightGBM、MLP、LR 的 AUC 都回到 0.50 附近。

完整的表和說明見 [results/a_experiments.md](results/a_experiments.md)、[results/e4_imbalance.md](results/e4_imbalance.md)，圖在 `results/figures/`。

## 方法

| 項目 | 內容 |
| :---- | :---- |
| 主要比較 | LightGBM、MLP（PyTorch，一層 64 個隱藏單元） |
| 參考模型 | logistic regression、Naive Bayes |
| 基準 | Random、Popularity |
| 特徵（97 維） | 內容 70、使用者歷史 22、熱門度與時間 5（點擊率用 Beta–Binomial 平滑） |
| 切分 | 依時間：11/09–11/13 訓練，11/14 驗證，11/15 測試 |
| 不平衡 | 類別權重（正樣本約 23.4 倍） |
| 指標 | AUC、MRR、nDCG@5/10、Hit Rate@5 |
| 實驗 | 模型比較、消融、冷啟動、類別不平衡處理、打亂標籤檢查 |

```text
MIND-small
  → 讀檔、展開、時間切分
  → 特徵（內容、歷史、熱門度與時間）
  → LightGBM、MLP、參考模型與基準
  → 指標、圖表、demo（現場算分）
```

細節、介面格式與驗收標準見 [規格書.md](規格書.md)，決定的原因和進度見 [決策紀錄.md](決策紀錄.md)。

## 目錄結構

```text
data/raw/         MIND-small 原始檔（不上傳）
data/processed/   特徵矩陣（不上傳）
python/           讀檔、特徵、模型、評分、實驗、demo
tests/            每個程式一個測試，直接用 python 執行
results/          指標表、調參與學習曲線紀錄、圖（分數檔、權重、demo 網頁不上傳）
```

## 環境

Python 3.13：numpy、pandas、scikit-learn、matplotlib、lightgbm、pyarrow、torch（CPU 版即可）

## 資料

從 [MIND 官方網站](https://msnews.github.io/) 下載 MIND-small 的訓練集與驗證集，解壓到：

```text
data/raw/train/   behaviors.tsv、news.tsv
data/raw/dev/     behaviors.tsv、news.tsv
```

資料有自己的使用條款，本 repo 不收錄任何資料檔，也不收錄由資料產生的分數檔、模型權重或 demo 網頁（內含新聞標題）。

## 重現步驟

先放好資料，再依序執行（都在專案根目錄）：

```text
python python/feat_content.py     內容特徵
python python/load.py             展開並依時間切分
python python/feat_pop.py         熱門度與時間特徵
python python/build.py            合併特徵
python python/baselines.py --splits val test
                                  Random、Popularity、Naive Bayes、LightGBM
python python/models.py --model lr --lr 0.1 --l2 1e-4 --splits val test
python python/models.py --model mlp --seeds 42 43 44 --lr 0.05 --l2 1e-3 --hidden 64 --splits val test
python python/evaluate.py --split test   指標表（val 或 test）
```

`baselines.py` 的預設參數就是最佳組合；`models.py` 的參數是調參選出的最佳組合（調參用 `tune.py`）。

實驗與圖：`tune.py`（調參）、`ablation.py`、`ablation_nn.py`（消融）、`compare.py`（冷啟動與 bootstrap）、`shuffle_test.py`、`shuffle_nn.py`（打亂標籤）、`figures.py`（圖）。各程式的參數見檔案開頭的說明。

## Demo

```text
python python/demo.py             載入一次，之後輸入 seed，每次開一個網頁
python python/demo.py --seed 7    只抽一次
```

依 seed 抽一次測試曝光，現場計算 LightGBM 和 MLP 的分數，列出兩者與熱門度各自的前 5 篇，並可揭曉實際點擊的名次。需要先跑完上面的步驟，產生 `results/weights/`。

## 分工

| 成員 | 負責 |
| :---- | :---- |
| 林子翔 | 資料、熱門度特徵、LightGBM、基準、評分、bootstrap、demo |
| 林蘇彥 | 內容與歷史特徵、LR、MLP、調參、結果圖表 |

## 參考資料

- F. Wu et al., "MIND: A Large-scale Dataset for News Recommendation," ACL 2020.
- G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," NeurIPS 2017.
