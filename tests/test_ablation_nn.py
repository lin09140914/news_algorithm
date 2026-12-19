"""ablation_nn.py 的測試，用假資料。

用法：python tests/test_ablation_nn.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_nn  # noqa: E402
import models  # noqa: E402
from test_models import quiet, write_split  # noqa: E402


def test_ablation():
    with tempfile.TemporaryDirectory() as tmp:
        d, out = Path(tmp), Path(tmp) / "results"
        write_split(d, "train", 800, 0)
        write_split(d, "val", 300, 1)
        # 4 欄：x0、x1（XOR 的兩個因子）屬於 content，x2 是 history，第 4 欄常數是 popularity
        groups = ["content", "content", "history", "popularity"]
        (d / "columns.json").write_text(json.dumps(
            [{"name": f"c{i}", "group": g} for i, g in enumerate(groups)]), encoding="utf-8")

        # 留下全部欄位時，標準化的算法要和 models.fit_scaler 完全一樣
        X = np.load(d / "X_train.npy", mmap_mode="r")
        for got, want in zip(ablation_nn._scaler(X, np.arange(4), chunk=700), models.fit_scaler(X, chunk=700)):
            assert np.allclose(got, want)
        del X

        params = {"lr": 0.05, "l2": 1e-3, "hidden": 16}
        tables = ablation_nn.run(d, out, splits=("val",), seeds=(1, 2), epochs=8, params=params, log=quiet)
        table = tables["val"]
        assert list(table.index) == ["mlp_no_content", "mlp_no_content_std",
                                     "mlp_no_history", "mlp_no_history_std",
                                     "mlp_no_popularity", "mlp_no_popularity_std"]
        assert (out / "ablation_mlp_val.csv").exists()
        assert len(list((out / "scores" / "ablation").glob("scores_mlp_no_*_val.npy"))) == 3 * 2
        # 標籤主要靠 x0×x1（XOR），拿掉 content 就學不到；常數欄拿掉沒影響
        auc = table["auc"]
        assert auc["mlp_no_content"] < auc["mlp_no_popularity"] - 0.05, auc
        assert abs(auc["mlp_no_popularity"] - auc["mlp_no_history"]) < 0.2


if __name__ == "__main__":
    test_ablation()
    print("OK")
