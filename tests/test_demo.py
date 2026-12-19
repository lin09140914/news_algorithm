"""demo.py 的測試，用假資料。

用法：python tests/test_demo.py
"""
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import baselines  # noqa: E402
import demo  # noqa: E402
import models  # noqa: E402

quiet = lambda *_: None
N_NEWS = 40


def write_data(d):
    rng = np.random.default_rng(0)
    for split, n in (("train", 600), ("val", 100), ("test", 100)):
        size = np.where(np.arange(n) % 4 == 0, 6, 12)  # 每 4 次有 1 次候選太少
        group = np.repeat(np.arange(n), size).astype(np.int32)
        X = rng.normal(size=(len(group), 3)).astype(np.float32)
        y = (X[:, 0] + rng.normal(size=len(X)) > 1.2).astype(np.int8)
        y[np.r_[0, np.cumsum(size)[:-1]]] = 1
        for k, v in (("X", X), ("y", y), ("group", group),
                     ("pop_counts", np.column_stack([np.full(len(X), 99), rng.integers(0, 5, len(X))]))):
            np.save(d / f"{k}_{split}.npy", v)
        pd.DataFrame({"imp_idx": group, "news_idx": rng.integers(0, N_NEWS, len(X)), "label": y,
                      "time": pd.Timestamp("2019-11-15 08:00")}).to_parquet(d / f"samples_{split}.parquet")
        with open(d / f"hist_{split}.pkl", "wb") as f:
            pickle.dump([list(range(k % 10)) for k in range(n)], f)
    pd.DataFrame({"news_idx": range(N_NEWS), "news_id": [f"N{i}" for i in range(N_NEWS)],
                  "category": "news"}).to_csv(d / "news.csv", index=False)
    for s in ("train", "dev"):
        (d / "raw" / s).mkdir(parents=True)
        (d / "raw" / s / "news.tsv").write_text("".join(
            f"N{i}\tnews\tsub\tTitle <b>{i}</b>\tabs\turl\t[]\t[]\n" for i in range(N_NEWS)), encoding="utf-8")


def test_demo():
    with tempfile.TemporaryDirectory() as tmp:
        d, out = Path(tmp), Path(tmp) / "results"
        write_data(d)
        baselines.run(d, out, ["lgbm"], ("val", "test"), log=quiet, min_leaf=20)
        models.run("mlp", d, out, seeds=(42,), epochs=2, splits=("val", "test"), log=quiet)
        app = demo.Demo(d, out, d / "raw")

        # 抽到的都符合規則，同一個 seed 結果相同
        for seed in range(50):
            imp = app.pick(seed)
            assert imp == app.pick(seed)
            assert len(app.hist[imp]) >= 5 and app.start[imp + 1] - app.start[imp] >= 10
        assert len({app.pick(s) for s in range(50)}) > 10

        # V12：現場分數和批次分數檔一致
        assert max(demo.check(app, out, 20).values()) < 1e-5

        # 名次、點擊標示和分數對得起來
        view = app.show(app.pick(1))
        for m, s in view["scores"].items():
            assert (np.diff(s[view["order"][m]]) <= 0).all()
            assert view["rank"][m][view["order"][m][0]] == 1
        y = np.load(d / "y_test.npy")[app.start[view["imp"]]:app.start[view["imp"] + 1]]
        assert np.array_equal(view["clicked"], y == 1)
        page = demo.as_html(view, 1)
        assert "Title &lt;b&gt;" in page and "Title <b>" not in page  # 標題要跳脫
        assert "http" not in page  # 離線可用

        # 分數檔和 y 檔移走後照常執行，結果相同
        del app
        for f in [*(out / "scores").iterdir(), *d.glob("y_*.npy")]:
            f.unlink()
        again = demo.Demo(d, out, d / "raw")
        later = again.show(again.pick(1))
        assert all(np.array_equal(later["scores"][m], s) for m, s in view["scores"].items())
        del again, later


if __name__ == "__main__":
    test_demo()
    print("OK")
