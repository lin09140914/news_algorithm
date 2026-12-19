"""A：Random、Popularity、Naive Bayes、LightGBM（規格書 5.4、5.5）。

讀 build.py 產生的 X、y、group 和 feat_pop.py 產生的 pop_counts，在 results/ 輸出
  scores/scores_{random,popularity,nb,lgbm}_{split}.npy   每列一個分數，列順序同 X
  weights/lgbm.txt                                        LightGBM 模型檔（demo 用）

NB 和 LightGBM 的訓練列用 build.downsample 抽，和 LR、MLP 完全相同。
樹模型不需要標準化，所以直接用 X。

用法：
  python python/baselines.py                   四個都跑
  python python/baselines.py --models lgbm --num-leaves 63
test 的分數要明講才算：--splits val test
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.naive_bayes import GaussianNB

from build import downsample
from feat_content import ROOT
from models import DEFAULT_IMBALANCE, group_auc

MODELS = ["random", "popularity", "nb", "lgbm"]


def training_rows(data_dir, imbalance):
    """回傳（訓練用的 X, y, 正類權重）。imbalance：downsample、none、weight，意思同 models.py。"""
    X = np.load(data_dir / "X_train.npy", mmap_mode="r")
    y = np.load(data_dir / "y_train.npy")
    if imbalance == "downsample":
        rows = downsample(y, np.load(data_dir / "group_train.npy"))
        X, y = X[rows], y[rows]
    pos_weight = float((y == 0).sum() / (y == 1).sum()) if imbalance == "weight" else 1.0
    return X, y, pos_weight


def in_chunks(predict, X, chunk=500_000):
    return np.concatenate([predict(np.asarray(X[s:s + chunk])) for s in range(0, len(X), chunk)])


def train_nb(X, y, pos_weight=1.0):
    """正類權重只會讓所有分數加上同一個數，所以 weight 和 none 的排序相同。"""
    nb = GaussianNB()
    for s in range(0, len(y), 500_000):  # 分批累加平均和變異數，全部列一次算記憶體不夠
        part = y[s:s + 500_000]
        nb.partial_fit(np.asarray(X[s:s + 500_000]), part, classes=[0, 1],
                       sample_weight=np.where(part == 1, pos_weight, 1.0))
    return nb


def nb_score(model, X):
    """點擊和沒點的對數機率差。直接用機率的話，很多列會擠在 0 或 1 變成同分。"""
    log_prob = model.predict_joint_log_proba(X)
    return log_prob[:, 1] - log_prob[:, 0]


def train_lgbm(X, y, val, pos_weight=1.0, num_leaves=15, lr=0.1, min_leaf=500,
               rounds=2000, patience=50, seed=42, log=print):
    """參數預設值是 27 組調參選出的最佳組合（results/e4_imbalance.md）。

    val 是 (X, y, group)。每加一棵樹就算 val AUC，連續 patience 棵沒進步就停，取最好的一次。

    用的是每次曝光的平均 AUC（group_auc），和 MLP 停止訓練的標準相同。
    """
    params = {"objective": "binary", "metric": "None", "num_leaves": num_leaves,
              "learning_rate": lr, "min_data_in_leaf": min_leaf, "scale_pos_weight": pos_weight,
              "seed": seed, "deterministic": True, "force_row_wise": True, "verbosity": -1}
    train_set = lgb.Dataset(X, y)
    val_set = lgb.Dataset(val[0], val[1], reference=train_set)
    model = lgb.train(
        params, train_set, num_boost_round=rounds, valid_sets=[val_set], valid_names=["val"],
        feval=lambda score, data: ("auc", group_auc(val[1], score, val[2]), True),
        callbacks=[lgb.early_stopping(patience, verbose=False)])
    auc = model.best_score["val"]["auc"]
    log(f"  num_leaves={num_leaves} lr={lr} min_leaf={min_leaf}："
        f"{model.best_iteration} 棵樹，val AUC {auc:.4f}")
    return model, auc


def run(data_dir, out_dir, names=MODELS, splits=("val",), imbalance=DEFAULT_IMBALANCE, seed=42,
        log=print, **lgbm_params):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    weights, scores = out_dir / "weights", out_dir / "scores"
    weights.mkdir(parents=True, exist_ok=True)
    scores.mkdir(parents=True, exist_ok=True)

    predict = {}
    if "nb" in names or "lgbm" in names:
        X, y, pos_weight = training_rows(data_dir, imbalance)
        log(f"訓練 {len(y)} 列（{imbalance}），{X.shape[1]} 維")
    if "nb" in names:
        nb = train_nb(X, y, pos_weight)
        predict["nb"] = lambda part: nb_score(nb, part)
    if "lgbm" in names:
        val = tuple(np.load(data_dir / f"{k}_val.npy") for k in ("X", "y", "group"))
        model, _ = train_lgbm(X, y, val, pos_weight, seed=seed, log=log, **lgbm_params)
        path = weights / "lgbm.txt"
        model.save_model(path, num_iteration=model.best_iteration)
        saved = lgb.Booster(model_file=path)  # 用存檔算分，demo 現場算的才會一樣（V12）
        predict["lgbm"] = saved.predict

    for split in splits:
        X_split = np.load(data_dir / f"X_{split}.npy", mmap_mode="r")
        y_split, group = (np.load(data_dir / f"{k}_{split}.npy") for k in ("y", "group"))
        for name in names:
            if name == "random":
                score = np.random.default_rng(seed).random(len(y_split))
            elif name == "popularity":
                score = np.load(data_dir / f"pop_counts_{split}.npy")[:, 1]  # 這次曝光前的累積點擊數
            else:
                score = in_chunks(predict[name], X_split)
            np.save(scores / f"scores_{name}_{split}.npy", score)
            log(f"{name} {split} AUC {group_auc(y_split, score, group):.4f}")


def main():
    parser = argparse.ArgumentParser(description="基準模型和 LightGBM")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--splits", nargs="+", default=["val"])
    parser.add_argument("--imbalance", choices=["downsample", "none", "weight"], default=DEFAULT_IMBALANCE)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--min-leaf", type=int, default=500)
    args = parser.parse_args()

    needed = [f"{k}_{s}.npy" for s in sorted({"train", "val", *args.splits}) for k in ("X", "y", "group")]
    needed += [f"pop_counts_{s}.npy" for s in args.splits]
    missing = [n for n in needed if not (args.data / n).exists()]
    if missing:
        raise SystemExit(f"{args.data} 缺少 {', '.join(missing)}，請先跑 feat_pop.py 和 build.py")

    run(args.data, args.out, args.models, args.splits, args.imbalance,
        num_leaves=args.num_leaves, lr=args.lr, min_leaf=args.min_leaf)


if __name__ == "__main__":
    main()
