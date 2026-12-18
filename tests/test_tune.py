"""tune.py 的測試，用假資料。

用法：python tests/test_tune.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune  # noqa: E402
from test_models import quiet, write_split  # noqa: E402

SMALL = {"lr": (0.05, 0.1), "l2": (0.0, 1e-3), "hidden": (16, 32)}


def test_tune():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write_split(d, "train", 1000, 0)
        write_split(d, "val", 300, 1)
        csv_path = d / "out" / "tuning_mlp.csv"

        rows = tune.tune("mlp", d, csv_path, epochs=4, grid=SMALL, log=quiet)
        assert len(rows) == 8                                    # 2×2×2
        assert len({(r["lr"], r["l2"], r["hidden"]) for r in rows}) == 8
        assert all(0.5 < float(r["val_auc"]) <= 1 for r in rows)

        # 再跑一次不會重複訓練，CSV 也不會變長
        before = csv_path.read_text(encoding="utf-8")
        assert len(tune.tune("mlp", d, csv_path, epochs=4, grid=SMALL, log=quiet)) == 8
        assert csv_path.read_text(encoding="utf-8") == before

        # 格點加大時只補沒跑過的
        bigger = {**SMALL, "hidden": (16, 32, 64)}
        assert len(tune.tune("mlp", d, csv_path, epochs=4, grid=bigger, log=quiet)) == 12

        # LR 沒有隱藏層，只有 lr × λ
        lr_rows = tune.tune("lr", d, d / "out" / "tuning_lr.csv", epochs=4, grid=SMALL, log=quiet)
        assert len(lr_rows) == 4
        top = tune.best_first(rows)[0]
        assert float(top["val_auc"]) == max(float(r["val_auc"]) for r in rows)


if __name__ == "__main__":
    test_tune()
    print("OK")
