"""A：課堂 demo（規格書 5.8）。抽一次 test 曝光，現場算 LightGBM、MLP 的分數，列出各自的前 5 篇。

  python python/demo.py                 上台用：載入一次，之後一直輸入 seed，每次開一個網頁
  python python/demo.py --seed 7        只抽一次，產生網頁並用瀏覽器打開（可離線）；加 --text 在終端機也列出
  python python/demo.py --check 20      V12：現場分數和批次分數檔逐篇比對

抽法固定：歷史 ≥ 5 篇、候選 ≥ 10 篇的曝光裡，用 seed 隨機抽一次。同一個 seed 每次結果相同。
模型事先訓練好，分數現場算：LightGBM 讀 lgbm.txt；MLP 讀 mlp_s42.pt、mean.npy、std.npy。
熱門度是這次曝光之前的累積點擊數。--seed 不讀 scores_*.npy 和 y_*.npy；
實際點擊只用來標示，不進入算分。

網頁的圓餅圖是這個人全部歷史的類別比例：最多的 5 類，其餘併成「其他」，沒有類別的算「未標籤」。

網頁裡有 MIND 的新聞標題，存在 results/demo/，不可上傳。
"""
import argparse
import html
import pickle
import time
import webbrowser
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import models
from feat_content import ROOT, read_news

MIN_HISTORY, MIN_CANDIDATES, TOP, RECENT = 5, 10, 5, 5
NAMES = {"lgbm": "LightGBM", "mlp": "MLP", "popularity": "熱門度"}
CATEGORY = {"news": "新聞", "sports": "體育", "finance": "財經", "foodanddrink": "美食", "travel": "旅遊",
            "lifestyle": "生活", "video": "影片", "weather": "天氣", "health": "健康", "autos": "汽車", "tv": "電視",
            "music": "音樂", "entertainment": "娛樂", "movies": "電影", "kids": "兒童", "middleeast": "中東",
            "northamerica": "北美", "games": "遊戲"}
SLICES = 5
PALETTE = ("#257de0", "#f47230", "#00a37a", "#8e5bd0", "#e0b020")
OTHER, UNLABELED = ("其他", "#8793a1"), ("未標籤", "#d3d9e0")


class Demo:
    """載入一次，之後每抽一次曝光只讀那幾列特徵。"""

    def __init__(self, data_dir, out_dir, raw_dir=None, split="test"):
        data_dir, weights = Path(data_dir), Path(out_dir) / "weights"
        self.X = np.load(data_dir / f"X_{split}.npy", mmap_mode="r")
        self.clicks = np.load(data_dir / f"pop_counts_{split}.npy", mmap_mode="r")
        self.samples = pd.read_parquet(data_dir / f"samples_{split}.parquet")
        with open(data_dir / f"hist_{split}.pkl", "rb") as f:
            self.hist = pickle.load(f)
        imp = self.samples.imp_idx.to_numpy()
        self.start = np.searchsorted(imp, np.arange(len(self.hist) + 1))  # 同一次曝光的列連在一起
        length = np.array([len(h) for h in self.hist])
        self.eligible = np.flatnonzero((length >= MIN_HISTORY) & (np.diff(self.start) >= MIN_CANDIDATES))

        self.news = pd.read_csv(data_dir / "news.csv", usecols=["news_id", "category"])
        self.news["category"] = self.news.category.fillna("")
        if raw_dir is not None:
            raw = pd.concat([read_news(Path(raw_dir) / s / "news.tsv") for s in ("train", "dev")])
            titles = raw.drop_duplicates("news_id").set_index("news_id").title
            self.news["title"] = self.news.news_id.map(titles)

        self.lgbm = lgb.Booster(model_file=weights / "lgbm.txt")
        self.mlp = models.load_model(weights / "mlp_s42.pt")
        self.mean, self.std = np.load(weights / "mean.npy"), np.load(weights / "std.npy")

    def pick(self, seed):
        return int(np.random.default_rng(seed).choice(self.eligible))

    def score(self, imp):
        """現場算這次曝光每篇候選的分數。"""
        rows = slice(self.start[imp], self.start[imp + 1])
        X = np.asarray(self.X[rows])
        return {"lgbm": self.lgbm.predict(X),
                "mlp": models.predict(self.mlp, X, self.mean, self.std),
                "popularity": np.asarray(self.clicks[rows, 1], np.float64)}

    def show(self, imp):
        """畫面需要的內容。rank[模型][i] 是第 i 篇候選的名次，從 1 開始。"""
        part = self.samples.iloc[self.start[imp]:self.start[imp + 1]]
        began = time.perf_counter()
        scores = self.score(imp)
        seconds = time.perf_counter() - began
        tie = np.random.default_rng(42).random(len(part))  # 同分打散，不照原始順序
        order = {m: np.lexsort((tie, -s)) for m, s in scores.items()}
        rank = {m: np.argsort(o) + 1 for m, o in order.items()}
        return {"imp": imp, "time": part.time.iloc[0], "seconds": seconds,
                "history": self.news.iloc[self.hist[imp][-RECENT:][::-1]],
                "history_count": len(self.hist[imp]),
                "slices": category_slices(self.news.category.iloc[self.hist[imp]]),
                "candidates": self.news.iloc[part.news_idx.to_numpy()].reset_index(drop=True),
                "clicked": part.label.to_numpy() == 1, "scores": scores, "order": order, "rank": rank}


def category_slices(categories):
    """圓餅圖的每一塊：（名稱, 顏色, 篇數），篇數加起來等於歷史篇數。"""
    counts = pd.Series(list(categories), dtype=object).value_counts()
    missing = int(counts.get("", 0))
    counts = counts.drop("", errors="ignore").sort_index().sort_values(ascending=False, kind="stable")
    slices = [(f"{CATEGORY.get(c, '')} {c}".strip(), color, int(n))
              for (c, n), color in zip(counts.iloc[:SLICES].items(), PALETTE)]
    slices += [(*kind, n) for kind, n in ((OTHER, int(counts.iloc[SLICES:].sum())), (UNLABELED, missing)) if n]
    return slices


def pie(slices):
    total = sum(n for _, _, n in slices)
    stops, legend, start = [], [], 0.0
    for name, color, n in slices:
        end = start + 100 * n / total
        stops.append(f"{color} {start:.3f}% {end:.3f}%")
        legend.append(f'<tr><td><i style="background:{color}"></i>{html.escape(name)}</td>'
                      f"<td>{n} 篇</td><td>{100 * n / total:.0f}%</td></tr>")
        start = end
    return (f'<div class="pie" style="background:conic-gradient({",".join(stops)})"></div>'
            f'<table class="legend">{"".join(legend)}</table>')


def as_text(view, seed):
    lines = [f"seed {seed}｜第 {view['imp']} 次曝光｜{view['time']:%Y-%m-%d %H:%M}｜"
             f"歷史 {view['history_count']} 篇｜候選 {len(view['candidates'])} 篇｜算分 {view['seconds'] * 1000:.0f} 毫秒",
             "", "最近點過："]
    lines += [f"  [{r.category}] {r.title}" for r in view["history"].itertuples()]
    for m, order in view["order"].items():
        lines += ["", f"{NAMES[m]} 前 {TOP} 篇（★ 是實際點擊）："]
        for k, i in enumerate(order[:TOP], 1):
            r = view["candidates"].iloc[i]
            lines.append(f"  {k}. {'★' if view['clicked'][i] else '　'} [{r.category}] {r.title}")
    lines += ["", "實際點擊的名次："]
    for i in np.flatnonzero(view["clicked"]):
        ranks = "、".join(f"{NAMES[m]} 第 {view['rank'][m][i]}" for m in view["rank"])
        lines.append(f"  {view['candidates'].title[i]}：{ranks}")
    return "\n".join(lines)


STYLE = """
:root{--ink:#1b2430;--soft:#5d6978;--line:#d9dfe6;--bg:#f4f6f8;--hit:#0b7a4b;--hitbg:#dff5ea}
*{box-sizing:border-box}body{margin:0;padding:24px 36px;background:var(--bg);color:var(--ink);
font:18px/1.4 "Microsoft JhengHei","Segoe UI",sans-serif}
h1{font-size:28px;margin:0 0 4px}h2{font-size:22px;margin:0 0 10px}.meta{color:var(--soft);margin-bottom:16px}
.history{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px 18px;margin-bottom:16px}
.history{display:grid;grid-template-columns:1fr auto;gap:28px}.taste{display:flex;align-items:center;gap:20px}
.pie{width:150px;height:150px;border-radius:50%;flex:none}.legend{border-collapse:collapse;font-size:16px}
.legend td{padding:1px 0 1px 12px;text-align:right;white-space:nowrap}.legend td:first-child{text-align:left;padding-left:0}
.legend i{display:inline-block;width:13px;height:13px;border-radius:3px;margin-right:8px}
.history p{margin:4px 0;font-size:17px}.cat{display:inline-block;font-size:14px;color:var(--soft);
border:1px solid var(--line);border-radius:5px;padding:0 7px;margin-right:8px;background:var(--bg)}
.cols{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
.col{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.item{display:flex;gap:10px;padding:9px 8px;border-top:1px solid var(--line);min-height:84px}
.no{font-size:22px;font-weight:700;color:var(--soft);flex:0 0 22px}.tag{display:none;white-space:nowrap;color:var(--hit);font-weight:700}
.open .hit{background:var(--hitbg);border-radius:8px}.open .hit .tag{display:inline}.open .hit .no{color:var(--hit)}
button{font:inherit;font-weight:700;margin:16px 0;padding:10px 26px;border:0;border-radius:8px;background:var(--ink);
color:#fff;cursor:pointer}.answer{display:none;background:var(--hitbg);border-radius:10px;padding:12px 18px}
.open .answer{display:block}.answer table{border-collapse:collapse;width:100%}
.answer th,.answer td{text-align:left;padding:6px 10px}.answer th{color:var(--soft);font-weight:600}
.answer td.r{font-size:22px;font-weight:700;white-space:nowrap}
"""


def as_html(view, seed):
    def line(r):
        return f'<span class="cat">{html.escape(r.category)}</span>{html.escape(str(r.title))}'

    columns = []
    for m, order in view["order"].items():
        items = "".join(
            f'<div class="item{" hit" if view["clicked"][i] else ""}"><div class="no">{k}</div>'
            f'<div>{line(view["candidates"].iloc[i])} <span class="tag">✔ 實際點擊</span></div></div>'
            for k, i in enumerate(order[:TOP], 1))
        columns.append(f'<section class="col"><h2>{NAMES[m]}</h2>{items}</section>')
    answer = "".join(
        f'<tr><td>{line(view["candidates"].iloc[i])}</td>'
        + "".join(f'<td class="r">第 {view["rank"][m][i]} 名</td>' for m in view["rank"]) + "</tr>"
        for i in np.flatnonzero(view["clicked"]))
    history = "".join(f"<p>{line(r)}</p>" for r in view["history"].itertuples())
    heads = "".join(f"<th>{NAMES[m]}</th>" for m in view["rank"])
    return f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>動態牆 demo seed {seed}</title>
<style>{STYLE}</style><body>
<h1>這位使用者會點哪一篇？</h1>
<div class="meta">seed {seed}｜{view['time']:%Y-%m-%d %H:%M}｜候選 {len(view['candidates'])} 篇｜現場算分 {view['seconds'] * 1000:.0f} 毫秒</div>
<div class="history"><div><h2>他最近點過（共 {view['history_count']} 篇，列 {len(view['history'])} 篇）</h2>{history}</div>
<div><h2>他愛看什麼（全部 {view['history_count']} 篇）</h2><div class="taste">{pie(view['slices'])}</div></div></div>
<div class="cols">{''.join(columns)}</div>
<button>揭曉實際點擊（空白鍵）</button>
<div class="answer"><table><tr><th>實際點擊的新聞</th>{heads}</tr>{answer}</table></div>
<script>const button=document.querySelector('button');
function toggle(){{document.body.classList.toggle('open');
if(document.body.classList.contains('open'))document.querySelector('.answer').scrollIntoView({{block:'end'}})}}
button.addEventListener('click',()=>{{toggle();button.blur()}});
addEventListener('keydown',e=>{{if(e.code==='Space'){{e.preventDefault();toggle()}}}});
if(location.hash==='#open')toggle()</script></body></html>"""


def check(demo, out_dir, count, split="test"):
    """V12：抽 count 次曝光，現場分數和批次分數檔的最大差距。"""
    batch = {m: np.load(Path(out_dir) / "scores" / f"scores_{f}_{split}.npy", mmap_mode="r")
             for m, f in (("lgbm", "lgbm"), ("mlp", "mlp_s42"))}
    worst = dict.fromkeys(batch, 0.0)
    for seed in range(count):
        imp = demo.pick(seed)
        live = demo.score(imp)
        for m in batch:
            saved = batch[m][demo.start[imp]:demo.start[imp + 1]]
            worst[m] = max(worst[m], float(np.abs(live[m] - saved).max()))
    return worst


def main():
    parser = argparse.ArgumentParser(description="動態牆 demo")
    parser.add_argument("--seed", type=int, help="不給就進入連續輸入模式")
    parser.add_argument("--text", action="store_true", help="在終端機列出內容（會直接看到答案）")
    parser.add_argument("--check", type=int, metavar="N", help="抽 N 次曝光做 V12 比對")
    parser.add_argument("--no-open", action="store_true", help="只存檔，不開瀏覽器")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    demo = Demo(args.data, args.out, None if args.check else args.raw)
    if args.seed is not None and args.seed < 0:
        raise SystemExit("seed 要是 0 以上的整數")
    if args.check:
        worst = check(demo, args.out, args.check)
        ok = all(w < 1e-5 for w in worst.values())
        print(f"V12  {args.check} 次曝光，最大差距 {worst}：{'通過' if ok else '沒通過'}")
        raise SystemExit(0 if ok else 1)
    def present(seed):
        view = demo.show(demo.pick(seed))
        path = args.out / "demo" / f"demo_seed{seed}.html"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(as_html(view, seed), encoding="utf-8")
        if args.text:
            print(as_text(view, seed))
        print(f"網頁：{path}（現場算分 {view['seconds'] * 1000:.0f} 毫秒）")
        if not args.no_open:
            webbrowser.open(path.resolve().as_uri())

    if args.seed is not None:
        present(args.seed)
        return
    print("載入完成。")
    while True:
        try:
            text = input("輸入 seed（0 以上的整數，Enter 結束）：").strip()
        except EOFError:
            break
        if not text:
            break
        if text.isdecimal():
            present(int(text))
        else:
            print("請輸入 0 以上的整數")


if __name__ == "__main__":
    main()
