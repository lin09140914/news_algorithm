"""B：結果圖表（E1、E2、E3、MLP 調參、學習曲線），讀 results/ 裡的 CSV，輸出 results/figures/*.png。

圖是靜態的、白底。配色：LightGBM 藍、MLP 橘、LR 青（類別色照固定順序），基準模型用灰；
橘色和青色對白底的對比低於 3:1，所以每個點都直接標數字。
新的結果檔（LR、MLP 消融）一出現，重跑這個程式就會自動補進圖裡。

用法：python python/figures.py
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from feat_content import ROOT  # noqa: E402

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"
COLOR = {"LightGBM": "#257de0", "MLP": "#f47230", "LR": "#00b894"}
GRAY = "#9c9c9c"
NAMES = {"lgbm": "LightGBM", "mlp": "MLP", "mlp_mean": "MLP", "lr": "LR", "nb": "Naive Bayes",
         "popularity": "Popularity", "random": "Random"}
GROUP_NAMES = {"content": "內容", "history": "使用者歷史", "popularity": "熱門度與時間"}

plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "Noto Sans CJK TC", "DejaVu Sans"],
    "axes.unicode_minus": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.grid": False, "font.size": 11,
})


def style(ax, grid="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=1)
        ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def read(results, name):
    path = results / name
    return pd.read_csv(path) if path.exists() else None


def e1(results, out, split="test"):
    """六種模型（有幾種畫幾種）在 AUC 和 nDCG@5 上的比較。點是平均，MLP 的線是 3 個 seed 的標準差。"""
    table = read(results, f"metrics_{split}.csv")
    table = table.set_index("model")
    rows = {k: v for k, v in table.iterrows() if k in NAMES}
    order = sorted(rows, key=lambda k: rows[k]["auc"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, metric, title in zip(axes, ("auc", "ndcg5"), ("AUC", "nDCG@5")):
        for y, key in enumerate(order):
            name = NAMES[key]
            color = COLOR.get(name, GRAY)
            value = rows[key][metric]
            err = table.loc["mlp_std", metric] if key == "mlp_mean" and "mlp_std" in table.index else None
            if err is not None:
                ax.errorbar(value, y, xerr=err, color=color, capsize=3, linewidth=1.5, zorder=2)
            ax.scatter(value, y, s=90, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
            ax.annotate(f"{value:.4f}", (value, y), xytext=(0, 11), textcoords="offset points",
                        ha="center", color=INK, fontsize=10, zorder=4,
                        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})  # 蓋住底下的線
        ax.axvline(rows["random"][metric], color=MUTED, linestyle=(0, (6, 4)), linewidth=1.5, zorder=1)
        ax.set_yticks(range(len(order)), [NAMES[k] for k in order])
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.set_xlim(left=min(rows[k][metric] for k in order) - 0.04,
                    right=max(rows[k][metric] for k in order) + 0.025)
        style(ax)
    fig.suptitle(f"E1 模型比較（{split}，虛線是 Random）", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    return save(fig, out / f"fig_e1_{split}.png")


def e3(results, out, split="test"):
    cold, boot = read(results, f"coldstart_{split}.csv"), read(results, f"bootstrap_{split}.csv")
    labels = ["0", "1-5", "6-20", ">20"]
    counts = cold.drop_duplicates("history").set_index("history").impressions
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for key in ("lgbm", "mlp", "lr"):
        part = cold[cold.model == key].set_index("history").reindex(labels)
        if part.auc.isna().all():
            continue
        name = NAMES[key]
        left.plot(range(4), part.auc, color=COLOR[name], linewidth=2, solid_capstyle="round", label=name)
        left.scatter(range(4), part.auc, s=64, color=COLOR[name], edgecolor=SURFACE, linewidth=2, zorder=3)
        left.annotate(f"{part.auc.iloc[-1]:.4f}", (3, part.auc.iloc[-1]), xytext=(8, -3 if key == "mlp" else 3),
                      textcoords="offset points", color=INK, fontsize=10)
    left.set_xticks(range(4), [f"{l}\n（{counts[l]:,} 次）" for l in labels])
    left.set_xlim(-0.3, 3.7)
    left.set_title("依歷史篇數分組的 AUC", loc="left", color=INK, fontsize=12)
    left.legend(frameon=False, loc="upper left", labelcolor=INK)
    style(left, "y")

    part = boot[boot.metric == "auc"].set_index("history").reindex(labels)
    for x, (_, r) in enumerate(part.iterrows()):
        sig = r.low > 0 or r.high < 0
        color = COLOR["LightGBM"] if sig else GRAY
        right.plot([x, x], [r.low, r.high], color=color, linewidth=2, solid_capstyle="round")
        right.scatter(x, r["diff"], s=64, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
        right.annotate(f"{r['diff']:+.4f}", (x, r.high), xytext=(0, 6), textcoords="offset points",
                       ha="center", color=INK, fontsize=10)
    right.axhline(0, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.5)
    right.set_xticks(range(4), labels)
    right.set_xlim(-0.5, 3.5)
    right.set_ylim(part.low.min() - 0.001, part.high.max() * 1.18)  # 上面留白給數字
    right.set_title("LightGBM − MLP 的 AUC 差距", loc="left", color=INK, fontsize=12)
    right.annotate("線是 95% 區間（以使用者重抽）；藍色＝不含 0", (0.0, 1.0), xycoords="axes fraction",
                   xytext=(0, -2), textcoords="offset points", va="top", color=MUTED, fontsize=9)
    right.set_xlabel("歷史篇數")
    style(right, "y")
    fig.suptitle(f"E3 冷啟動（{split}）", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    return save(fig, out / f"fig_e3_{split}.png")


def e2(results, out, split="test"):
    """拿掉一組特徵之後 AUC 掉多少。LightGBM 一定有；MLP 的消融結果出現後會一起畫。"""
    metrics = read(results, f"metrics_{split}.csv").set_index("model")
    sources = [("LightGBM", read(results, f"ablation_lgbm_{split}.csv"), "lgbm", metrics.loc["lgbm", "auc"])]
    mlp = read(results, f"ablation_mlp_{split}.csv")
    if mlp is not None:
        sources.append(("MLP", mlp, "mlp", metrics.loc["mlp_mean", "auc"]))
    groups = ["content", "history", "popularity"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    height = 0.34 if len(sources) > 1 else 0.5
    for j, (name, table, prefix, full) in enumerate(sources):
        table = table.set_index("model")
        drops = [full - table.loc[f"{prefix}_no_{g}", "auc"] for g in groups]
        ypos = np.arange(len(groups)) + (j - (len(sources) - 1) / 2) * (height + 0.04)
        ax.barh(ypos, drops, height=height, color=COLOR[name], label=name)
        for y, d in zip(ypos, drops):
            ax.annotate(f"−{d:.4f}", (d, y), xytext=(6, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(groups)), [GROUP_NAMES[g] for g in groups])
    ax.invert_yaxis()
    ax.set_xlabel("拿掉這組特徵之後，AUC 下降多少")
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
    if len(sources) > 1:
        ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    ax.set_title(f"E2 消融（{split}；參數沿用完整特徵的最佳組合，沒有重調）", loc="left", color=INK, fontsize=12)
    style(ax)
    fig.tight_layout()
    return save(fig, out / f"fig_e2_{split}.png")


def tuning(results, out):
    """MLP 的 27 組調參：每個 λ 一個小圖，列是學習率、欄是隱藏層寬度，顏色是 val AUC。"""
    table = read(results, "tuning_mlp.csv")
    lrs, hiddens, l2s = (sorted(table[c].unique()) for c in ("lr", "hidden", "l2"))
    vmin, vmax = table.val_auc.min(), table.val_auc.max()
    cmap = LinearSegmentedColormap.from_list("blue", ["#eaf2fc", "#0f4c9c"])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    best = table.loc[table.val_auc.idxmax()]
    for ax, l2 in zip(axes, l2s):
        grid = np.array([[table[(table.l2 == l2) & (table.lr == lr) & (table.hidden == h)].val_auc.iloc[0]
                          for h in hiddens] for lr in lrs])
        ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for i, lr in enumerate(lrs):
            for j, h in enumerate(hiddens):
                v = grid[i, j]
                dark = (v - vmin) / (vmax - vmin) > 0.55
                ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=10,
                        color="#ffffff" if dark else INK)
                if (lr, h, l2) == (best.lr, best.hidden, best.l2):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=2))
        ax.set_xticks(range(len(hiddens)), [int(h) for h in hiddens])
        ax.set_yticks(range(len(lrs)), lrs)
        ax.set_xlabel("隱藏層寬度")
        ax.set_title(f"λ = {l2:g}", loc="left", color=INK, fontsize=12)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("學習率")
    fig.suptitle("MLP 調參（val AUC，seed 42；框起來的是最佳）", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    return save(fig, out / "fig_tuning_mlp.png")


def curves(results, out):
    """最佳組合 3 個 seed 的 val AUC 隨 epoch 的變化；虛線是 LightGBM 的 val AUC。"""
    fig, ax = plt.subplots(figsize=(8, 4))
    for seed, color in zip((42, 43, 44), ("#257de0", "#f47230", "#00b894")):
        path = results / f"history_mlp_s{seed}.json"
        if not path.exists():
            continue
        h = json.loads(path.read_text(encoding="utf-8"))
        epochs = [r["epoch"] for r in h]
        auc = [r["val_auc"] for r in h]
        ax.plot(epochs, auc, color=color, linewidth=2, solid_capstyle="round", label=f"seed {seed}")
        best = int(np.argmax(auc))
        ax.scatter(epochs[best], auc[best], s=64, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(f"{auc[best]:.4f}", (epochs[best], auc[best]), xytext=(0, 9 if seed != 43 else -16),
                    textcoords="offset points", ha="center", color=INK, fontsize=10)
    metrics = read(results, "metrics_val.csv")
    if metrics is not None and (metrics.model == "lgbm").any():
        ref = metrics.set_index("model").loc["lgbm", "auc"]
        ax.axhline(ref, color=MUTED, linestyle=(0, (6, 4)), linewidth=1.5)
        ax.annotate(f"LightGBM {ref:.4f}", (20, ref), xytext=(0, 6), textcoords="offset points",
                    ha="right", color=MUTED, fontsize=10)
    ax.set_xlabel("epoch")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_title("MLP 學習曲線（val AUC；圓點是選到的 epoch）", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)
    style(ax, "y")
    fig.tight_layout()
    return save(fig, out / "fig_mlp_curves.png")


def main():
    parser = argparse.ArgumentParser(description="畫結果圖表")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    out = args.results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    made = [e1(args.results, out, args.split), e3(args.results, out, args.split),
            e2(args.results, out, args.split), tuning(args.results, out), curves(args.results, out)]
    for path in made:
        print(path)


if __name__ == "__main__":
    main()
