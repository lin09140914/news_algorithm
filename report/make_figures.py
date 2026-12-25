"""期末報告用的英文向量圖。讀 results/ 的 CSV、JSON，輸出 report/figures/*.pdf。

用法：python report/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUT = ROOT / "results", ROOT / "report" / "figures"
INK, MUTED, GRID, GRAY = "#191919", "#555555", "#e3e3e3", "#8c8c8c"
COLOR = {"lgbm": "#257de0", "mlp": "#f47230", "lr": "#00b894"}
NAME = {"lgbm": "LightGBM", "mlp": "MLP", "lr": "LR"}
MARK = {"lgbm": "o", "mlp": "s", "lr": "^"}  # 黑白列印時也分得出來
GROUPS = ["0", "1-5", "6-20", ">20"]
MINUS, DASH = "\N{MINUS SIGN}", "\N{EN DASH}"

plt.rcParams.update({
    "font.family": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "pdf.fonttype": 42,
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "legend.fontsize": 8,
})


def style(ax, grid):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def curves():
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for seed, color, mark in zip((42, 43, 44), COLOR.values(), MARK.values()):
        rows = json.loads((RESULTS / f"history_mlp_s{seed}.json").read_text(encoding="utf-8"))
        auc = np.array([r["val_auc"] for r in rows])
        best = int(auc.argmax())
        ax.plot(np.arange(1, len(auc) + 1), auc, color=color, linewidth=1.4)
        ax.plot(best + 1, auc[best], mark, color=color, markersize=6, markeredgecolor="white",
                label=f"seed {seed}: {auc[best]:.4f} (epoch {best + 1})")
    ref = pd.read_csv(RESULTS / "metrics_val.csv", index_col="model").auc["lgbm"]
    ax.axhline(ref, color=MUTED, linestyle=(0, (5, 3)), linewidth=1)
    ax.annotate(f"LightGBM {ref:.4f}", (20, ref), xytext=(0, 3), textcoords="offset points", ha="right")
    ax.set(xlabel="Epoch", ylabel="Validation AUC", xticks=[1, 5, 10, 15, 20], ylim=(0.674, 0.699))
    ax.legend(frameon=False, loc="lower right", handletextpad=0.2)
    style(ax, "y")
    save(fig, "curves.pdf")


def ablation():
    full = pd.read_csv(RESULTS / "metrics_test.csv", index_col="model").auc
    groups = {"popularity": "Popularity\nand time (5)", "history": "User\nhistory (22)", "content": "Content\n(70)"}
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for j, (model, key) in enumerate((("lgbm", "lgbm"), ("mlp", "mlp_mean"))):
        part = pd.read_csv(RESULTS / f"ablation_{model}_test.csv", index_col="model").auc
        drop = [full[key] - part[f"{model}_no_{g}"] for g in groups]
        y = np.arange(3) + (j - 0.5) * 0.36
        ax.barh(y, drop, height=0.32, color=COLOR[model], label=NAME[model])
        for yy, d in zip(y, drop):
            ax.annotate(f"{d:.4f}", (d, yy), xytext=(3, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(3), groups.values(), color=INK)
    ax.invert_yaxis()
    ax.set(xlabel="Decrease in test AUC after removing the group", xlim=(0, 0.103))
    ax.legend(frameon=False, loc="lower right")
    style(ax, "x")
    save(fig, "ablation.pdf")


def coldstart():
    cold = pd.read_csv(RESULTS / "coldstart_test.csv")
    count = cold.drop_duplicates("history").set_index("history").impressions
    labels = [g.replace("-", DASH) for g in GROUPS]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.3), gridspec_kw={"wspace": 0.3})
    lines = [("lgbm", COLOR["lgbm"], "LightGBM"), ("mlp", COLOR["mlp"], "MLP"), ("lr", COLOR["lr"], "LR"),
             ("popularity", GRAY, "Popularity")]
    for key, color, name in lines:
        auc = cold[cold.model == key].set_index("history").auc.reindex(GROUPS)
        left.plot(range(4), auc, color=color, linewidth=1.5, marker=MARK.get(key, "D"), markersize=5.5,
                  markeredgecolor="white", label=name)
        shift = {"lgbm": 3, "mlp": -3}.get(key, 0)
        left.annotate(f"{name} {auc.iloc[-1]:.4f}", (3, auc.iloc[-1]), xytext=(6, shift),
                      textcoords="offset points", va="center")
    left.set_xticks(range(4), [f"{g}\n({count[k]:,})" for g, k in zip(labels, GROUPS)])
    left.set(xlim=(-0.35, 4.6), ylabel="Test AUC", xlabel="Number of articles in the click history (number of impressions)")
    left.set_title("(a) AUC by history length", loc="left")
    style(left, "y")

    for split, dx, mark, face in (("val", -0.12, "s", "white"), ("test", 0.12, "o", COLOR["lgbm"])):
        boot = pd.read_csv(RESULTS / f"bootstrap_{split}.csv")
        part = boot[boot.metric == "auc"].set_index("history").reindex(GROUPS)
        x = np.arange(4) + dx
        right.vlines(x, part.low, part.high, color=COLOR["lgbm"], linewidth=1.5)
        right.plot(x, part["diff"], mark, color=COLOR["lgbm"], markerfacecolor=face, markersize=5,
                   label={"val": "validation (11/14)", "test": "test (11/15)"}[split])
    right.axhline(0, color=MUTED, linestyle=(0, (5, 3)), linewidth=1)
    right.set_xticks(range(4), labels)
    right.set(xlabel="Number of articles in the click history", ylabel=f"AUC, LightGBM {MINUS} MLP")
    right.set_title("(b) Difference with 95% bootstrap intervals", loc="left")
    right.legend(frameon=False, loc="lower right")
    style(right, "y")
    save(fig, "coldstart.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    curves()
    ablation()
    coldstart()
