"""models.py 的測試，用假資料。

用法：python tests/test_models.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import models  # noqa: E402

quiet = lambda *_: None


def write_split(d, split, n_groups, seed):
    """標籤由 x0、x1 的乘積決定（XOR）加上一點 x2 的線性訊號；第 4 欄是常數。"""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_groups * 20, 4)).astype(np.float32)
    X[:, 3] = 5.3
    signal = 2.5 * X[:, 0] * X[:, 1] + 1.0 * X[:, 2] - 2.0
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-signal))).astype(np.int8)
    np.save(d / f"X_{split}.npy", X)
    np.save(d / f"y_{split}.npy", y)
    np.save(d / f"group_{split}.npy", np.repeat(np.arange(n_groups), 20).astype(np.int32))
    return X, y


def test_group_auc():
    rng = np.random.default_rng(1)
    group = np.repeat(np.arange(50), 8)
    y = (rng.random(400) < 0.25).astype(int)
    score = rng.integers(0, 4, 400) / 4  # 很多同分
    each = [roc_auc_score(y[group == g], score[group == g])
            for g in range(50) if 0 < y[group == g].sum() < 8]
    assert np.isclose(models.group_auc(y, score, group), np.mean(each))


def test_training():
    with tempfile.TemporaryDirectory() as tmp:
        d, out = Path(tmp), Path(tmp) / "results"
        write_split(d, "train", 2000, 0)
        X_val, _ = write_split(d, "val", 500, 1)

        lr = models.run("lr", d, out, sklearn_check=True, epochs=10, log=quiet)
        mlp = models.run("mlp", d, out, hidden=32, epochs=10, log=quiet)
        assert lr["lr"] > 0.6                                  # 學得到線性訊號
        assert mlp["mlp_s42"] > lr["lr"] + 0.05                # XOR 只有 MLP 學得到
        assert abs(lr["lr"] - lr["sklearn_lr"]) < 0.005        # V6

        mean, std = (np.load(out / "weights" / f"{n}.npy") for n in ("mean", "std"))
        assert std[3] == 1                                     # 常數欄

        # 讀回權重現場算分，和批次分數檔一致（V12）
        model = models.load_model(out / "weights" / "mlp_s42.pt")
        batch = np.load(out / "scores" / "scores_mlp_s42_val.npy")
        assert np.allclose(models.predict(model, X_val[40:60], mean, std), batch[40:60], atol=1e-5)

        # 同一個 seed 重跑，分數一樣（V9）
        models.run("mlp", d, out, hidden=32, epochs=10, log=quiet)
        assert np.allclose(np.load(out / "scores" / "scores_mlp_s42_val.npy"), batch, atol=1e-6)

        # 另外兩種不平衡處理也能跑
        for imbalance in ("none", "downsample"):
            assert models.run("lr", d, out, imbalance=imbalance, epochs=3, log=quiet)[f"lr_{imbalance}"] > 0.6
            assert (out / "scores" / f"scores_lr_{imbalance}_val.npy").exists()
        # 預設做法的檔案不能被其他做法蓋掉
        assert np.allclose(np.load(out / "scores" / "scores_mlp_s42_val.npy"), batch, atol=1e-6)


if __name__ == "__main__":
    test_group_auc()
    test_training()
    print("OK")
