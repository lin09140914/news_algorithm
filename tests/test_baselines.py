"""baselines.py 的測試，用假資料。

用法：python tests/test_baselines.py
"""
import sys
import tempfile
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import baselines  # noqa: E402
from build import downsample  # noqa: E402
from evaluate import evaluate  # noqa: E402

quiet = lambda *_: None


def write_split(d, split, n_groups, seed):
    """標籤由 x0、x1 的乘積（只有樹學得到）和 x2（線性）決定。"""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_groups * 20, 4)).astype(np.float32)
    signal = 2.5 * X[:, 0] * X[:, 1] + X[:, 2] - 2
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-signal))).astype(np.int8)
    np.save(d / f"X_{split}.npy", X)
    np.save(d / f"y_{split}.npy", y)
    np.save(d / f"group_{split}.npy", np.repeat(np.arange(n_groups), 20).astype(np.int32))
    np.save(d / f"pop_counts_{split}.npy", np.column_stack([np.full(len(X), 99), np.arange(len(X))]))
    return X, y


def test_run():
    with tempfile.TemporaryDirectory() as tmp:
        d, out = Path(tmp), Path(tmp) / "results"
        X_train, y_train = write_split(d, "train", 1500, 0)
        X_val, y_val = write_split(d, "val", 500, 1)
        group = np.load(d / "group_val.npy")
        load = lambda name: np.load(out / "scores" / f"scores_{name}_val.npy")

        baselines.run(d, out, log=quiet)
        auc = {m: evaluate(y_val, load(m), group).auc for m in baselines.MODELS}
        assert abs(auc["random"] - 0.5) < 0.03
        assert auc["nb"] > 0.6                   # 學得到線性訊號
        assert auc["lgbm"] > auc["nb"] + 0.05    # 乘積只有樹學得到
        assert np.array_equal(load("popularity"), np.arange(len(y_val)))  # 用的是點擊數 c，不是曝光數 n

        # 訓練列和 LR、MLP 用的一樣
        rows = downsample(y_train, np.load(d / "group_train.npy"))
        X, y, _ = baselines.training_rows(d, "downsample")
        assert np.array_equal(X, X_train[rows]) and np.array_equal(y, y_train[rows])

        # 讀回模型檔現場算分，和批次分數檔一致（V12）
        first = load("lgbm")
        model = lgb.Booster(model_file=out / "weights" / "lgbm.txt")
        assert np.allclose(model.predict(X_val[40:60]), first[40:60], atol=1e-9)

        # 同 seed 重跑，分數一樣（V9）
        baselines.run(d, out, ["lgbm"], log=quiet)
        assert np.array_equal(load("lgbm"), first)

        # 另外兩種不平衡處理也能跑
        for imbalance in ("none", "weight"):
            baselines.run(d, out, ["nb", "lgbm"], imbalance=imbalance, log=quiet)
            assert evaluate(y_val, load("lgbm"), group).auc > 0.7


if __name__ == "__main__":
    test_run()
    print("OK")
