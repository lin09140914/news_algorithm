"""B：LR、MLP 的調參格點（規格書 5.4）。

資料只載入一次，格點上每一組各訓練一次，用 val AUC 挑。每跑完一組就寫進 CSV，
中斷後再執行會跳過已經跑完的組合。val 以外的資料不會讀。

格點：學習率 {0.01, 0.05, 0.1} × λ {0, 1e-4, 1e-3}；MLP 另外加隱藏層寬度 {32, 64, 128}。
調參用 seed 42；定案後再用 models.py 跑 3 個 seed（--seeds 42 43 44）。

輸出 results/tuning_{model}.csv。這個程式不存權重和分數。

用法：
  python python/tune.py --model mlp
  python python/tune.py --model lr
"""
import argparse
import csv
import itertools
import time
from pathlib import Path

import numpy as np
import torch

import models
from feat_content import ROOT

GRID = {"lr": (0.01, 0.05, 0.1), "l2": (0.0, 1e-4, 1e-3), "hidden": (32, 64, 128)}
FIELDS = ["lr", "l2", "hidden", "seed", "imbalance", "val_auc", "epochs", "seconds"]


def combos(kind, grid):
    hidden = grid["hidden"] if kind == "mlp" else (0,)  # LR 沒有隱藏層
    return list(itertools.product(grid["lr"], grid["l2"], hidden))


def read_done(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tune(kind, data_dir, out_csv, seed=42, imbalance=models.DEFAULT_IMBALANCE,
         epochs=20, grid=GRID, log=print):
    """回傳 CSV 裡所有的列（dict），已經跑過的不重跑。"""
    data_dir, out_csv = Path(data_dir), Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = read_done(out_csv)
    key = lambda r: (float(r["lr"]), float(r["l2"]), int(r["hidden"]), int(r["seed"]), r["imbalance"])
    finished = {key(r) for r in done}

    todo = [c for c in combos(kind, grid) if (*c, seed, imbalance) not in finished]
    log(f"{kind}：共 {len(combos(kind, grid))} 組，已完成 {len(done)}，要跑 {len(todo)}")
    if not todo:
        return done

    mean, std = models.fit_scaler(np.load(data_dir / "X_train.npy", mmap_mode="r"))
    X, y, pos_weight = models.training_data(data_dir, mean, std, imbalance)
    val = (models.standardize(np.load(data_dir / "X_val.npy"), mean, std),
           np.load(data_dir / "y_val.npy"), np.load(data_dir / "group_val.npy"))
    log(f"訓練 {len(y)} 列（{imbalance}），val {len(val[1])} 列，{X.shape[1]} 維")

    new_file = not out_csv.exists()
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        if new_file:
            writer.writeheader()
        for i, (lr, l2, hidden) in enumerate(todo, 1):
            started = time.time()
            torch.manual_seed(seed)
            model = models.make_model(kind, X.shape[1], hidden or 64)
            auc, history = models.train(model, X, y, val, seed, lr=lr, l2=l2, epochs=epochs,
                                        pos_weight=pos_weight, log=lambda *_: None)
            row = {"lr": lr, "l2": l2, "hidden": hidden, "seed": seed, "imbalance": imbalance,
                   "val_auc": f"{auc:.6f}", "epochs": len(history),
                   "seconds": f"{time.time() - started:.0f}"}
            writer.writerow(row)
            f.flush()
            done.append({k: str(v) for k, v in row.items()})
            log(f"[{i}/{len(todo)}] lr={lr} λ={l2} hidden={hidden}：val AUC {auc:.4f}"
                f"（{len(history)} epochs，{row['seconds']} 秒）")
    return done


def best_first(rows):
    return sorted(rows, key=lambda r: -float(r["val_auc"]))


def main():
    parser = argparse.ArgumentParser(description="LR、MLP 調參")
    parser.add_argument("--model", choices=["lr", "mlp"], required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--imbalance", choices=["downsample", "none", "weight"],
                        default=models.DEFAULT_IMBALANCE)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    needed = [f"{k}_{s}.npy" for s in ("train", "val") for k in ("X", "y", "group")]
    missing = [n for n in needed if not (args.data / n).exists()]
    if missing:
        raise SystemExit(f"{args.data} 缺少 {', '.join(missing)}，請先跑 python python/build.py")

    rows = tune(args.model, args.data, args.out / f"tuning_{args.model}.csv",
                seed=args.seed, imbalance=args.imbalance, epochs=args.epochs)
    print("\n前 5 名：")
    for r in best_first(rows)[:5]:
        print(f"  lr={r['lr']} λ={r['l2']} hidden={r['hidden']}  val AUC {float(r['val_auc']):.4f}")


if __name__ == "__main__":
    main()
