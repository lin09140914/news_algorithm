"""A：E2 消融的 LightGBM 部分（規格書 5.7）。

每次拿掉一組特徵（columns.json 的 content、history、popularity），用同一組最佳參數重新訓練，輸出
  results/scores/ablation/scores_lgbm_no_{group}_{split}.npy
  results/ablation_lgbm_{split}.csv   每一組拿掉之後的指標

停止訓練一樣看 val AUC。每組參數不重新調，所以看到的是「少了這組特徵」的影響。

用法：python python/ablation.py --splits val test
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baselines import in_chunks, train_lgbm, training_rows
from evaluate import evaluate
from feat_content import ROOT
from models import DEFAULT_IMBALANCE


def run(data_dir, out_dir, splits=("val",), imbalance=DEFAULT_IMBALANCE, log=print, **lgbm_params):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    folder = out_dir / "scores" / "ablation"
    folder.mkdir(parents=True, exist_ok=True)
    groups = np.array([c["group"] for c in json.loads(
        (data_dir / "columns.json").read_text(encoding="utf-8"))])
    X, y, pos_weight = training_rows(data_dir, imbalance)
    if X.shape[1] != len(groups):
        raise ValueError(f"X 有 {X.shape[1]} 欄，columns.json 有 {len(groups)} 欄")
    y_val, group_val = (np.load(data_dir / f"{k}_val.npy") for k in ("y", "group"))
    X_val = np.load(data_dir / "X_val.npy", mmap_mode="r")

    results = {s: {} for s in splits}
    for removed in dict.fromkeys(groups):
        keep = np.flatnonzero(groups != removed)
        log(f"拿掉 {removed}：剩 {len(keep)} 欄")
        model, _ = train_lgbm(X[:, keep], y, (X_val[:, keep], y_val, group_val), pos_weight,
                              log=log, **lgbm_params)
        for split in splits:
            X_split = np.load(data_dir / f"X_{split}.npy", mmap_mode="r")
            score = in_chunks(lambda part: model.predict(part[:, keep]), X_split)
            np.save(folder / f"scores_lgbm_no_{removed}_{split}.npy", score)
            results[split][f"lgbm_no_{removed}"] = evaluate(
                *(np.load(data_dir / f"y_{split}.npy"), score, np.load(data_dir / f"group_{split}.npy")))
    tables = {}
    for split in splits:
        tables[split] = pd.DataFrame(results[split]).T.rename_axis("model")
        tables[split].to_csv(out_dir / f"ablation_lgbm_{split}.csv", float_format="%.6f")
    return tables


def main():
    parser = argparse.ArgumentParser(description="LightGBM 消融")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--splits", nargs="+", default=["val"])
    args = parser.parse_args()
    for split, table in run(args.data, args.out, args.splits).items():
        print(f"\n{split}\n{table.to_string(float_format='%.4f')}")


if __name__ == "__main__":
    main()
