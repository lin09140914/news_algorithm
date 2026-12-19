"""shuffle_nn.py 和 models.train 的逐列權重，用假資料。

用法：python tests/test_shuffle_nn.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import models  # noqa: E402
import shuffle_nn  # noqa: E402
from test_models import quiet, write_split  # noqa: E402


def test_row_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.float32)
    # 權重全是 1，和不給權重、pos_weight=1 完全相同
    scores = []
    for kwargs in ({}, {"weight": np.ones(400, np.float32)}):
        torch.manual_seed(0)
        model = models.make_model("lr", 3)
        models.train(model, X, y, None, 0, epochs=3, log=quiet, **kwargs)
        scores.append(models.forward(model, X))
    assert np.allclose(*scores, atol=1e-6)

    # 權重是 0 的列不影響模型：把它們的標籤全部改掉，結果不變
    w = (np.arange(400) < 300).astype(np.float32)
    flipped = y.copy()
    flipped[300:] = 1 - flipped[300:]
    outs = []
    for label in (y, flipped):
        torch.manual_seed(0)
        model = models.make_model("lr", 3)
        models.train(model, X, label, None, 0, epochs=3, weight=w, log=quiet)
        outs.append(models.forward(model, X))
    assert np.allclose(*outs, atol=1e-6)
    # val=None 時回傳 None，不挑 epoch
    model = models.make_model("lr", 3)
    auc, history = models.train(model, X, y, None, 0, epochs=2, log=quiet)
    assert auc is None and len(history) == 2


def test_shuffle_nn():
    with tempfile.TemporaryDirectory() as tmp:
        d, out = Path(tmp), Path(tmp) / "results"
        write_split(d, "train", 600, 0)
        write_split(d, "test", 300, 2)
        configs = {"lr": {"lr": 0.1, "l2": 1e-4, "hidden": 0},
                   "mlp": {"lr": 0.05, "l2": 1e-3, "hidden": 16}}
        table = shuffle_nn.run(d, out, fraction=0.5, seeds=range(4), epochs=6, configs=configs, log=quiet)
        assert len(table) == 2 * 2 * 5                          # 模型 × 權重 × (對照 + 4 個 seed)
        assert (out / "shuffle_nn.csv").exists()
        verdict = shuffle_nn.verdicts(table)
        assert len(verdict) == 4
        # 假資料的訊號和曝光無關，所以兩種權重打亂後都應該在 0.5 附近，且低於沒打亂。
        # 資料很少、只有 4 個 seed，雜訊大，所以這裡的範圍比正式的 ±0.03 寬
        assert (verdict.shuffled_mean - 0.5).abs().max() < 0.15, verdict
        assert (verdict.shuffled_mean < verdict.normal).all(), verdict
        assert (verdict.normal > 0.6).all()


if __name__ == "__main__":
    test_row_weights()
    test_shuffle_nn()
    print("OK")
