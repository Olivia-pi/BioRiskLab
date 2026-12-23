"""python make_figure.py  -> results/figure1.png (needs matplotlib; the benchmark itself does not)"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
c = json.load(open(os.path.join(HERE, "results", "results.json")))["c"]
plt.rcParams.update({"font.sans-serif": ["Songti SC", "Heiti SC", "Noto Sans CJK SC"], "font.family": "sans-serif",
                     "axes.unicode_minus": False, "font.size": 9.5, "axes.edgecolor": "#c2c2c2", "axes.linewidth": .8,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666", "text.color": "#191919"})
BLUE, ORANGE = "#257de0", "#f47230"
fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.7), gridspec_kw=dict(wspace=.28, width_ratios=[1.1, 1]))
for x in (a, b):
    x.spines[["top", "right"]].set_visible(False); x.grid(color="#e7e7e7", lw=.6); x.set_axisbelow(True); x.tick_params(length=0)
lab = dict(A=("A 平均分配", (8, -3), "left"), B=("B 按成功率排序", (-8, 5), "right"), R=("R 每机制轮流投", (-8, -10), "right"),
           C=("C 考虑相关性，开头定死", (-8, 2), "right"), L=("L 只更新不分散", (-8, -7), "right"), D=("D 考虑相关性并更新", (-2, 9), "right"))
for k, (t, off, ha) in lab.items():
    m = c["main"][k]; hi = k == "D"
    a.scatter(100 * m["P_any"], m["E_n"], s=62 if hi else 46, color=BLUE if hi else "#8a8a8a", edgecolor="white", lw=1.5, zorder=3)
    a.annotate(t, (100 * m["P_any"], m["E_n"]), xytext=off, textcoords="offset points", ha=ha, fontsize=9)
a.set_xlim(87.4, 94.2); a.set_ylim(1.9, 3.0)
a.set_xlabel("至少 1 个项目推进的概率（%）"); a.set_ylabel("平均推进项目数")
a.set_title("两个指标给出的排名不一样", loc="left", fontsize=10.5)
rows = c["misspec_rho"]["rows"]; xs = [r["rho_true"] for r in rows]; j = c["misspec_rho"]["assumed"].index(.4)
for name, get, col, dx, off in (("D：按 rho=0.4 分散并更新", lambda r: r["D_minus_B"][j]["P_any"], BLUE, -.006, (2, -20)),
                           ("R：每机制轮流投，不用估 rho", lambda r: r["R_minus_B"]["P_any"], ORANGE, .006, (-10, 14))):
    y = [[100 * v for v in get(r)] for r in rows]; X = [x + dx for x in xs]
    b.errorbar(X, [v[0] for v in y], yerr=[[v[0] - v[1] for v in y], [v[2] - v[0] for v in y]], color=col, lw=2, marker="o", ms=6,
               mec="white", mew=1, elinewidth=1, label=name)
b.axhline(0, color="#8a8a8a", lw=1); b.set_xticks(xs); b.legend(frameon=False, loc="upper left", fontsize=9)
b.set_ylim(-3.2, 10.2)
b.set_xlabel("真实的机制内相关 rho（潜变量）"); b.set_ylabel("比 B 多出的概率（百分点）")
b.set_title("真实相关越低，分散的好处越小；到 0 时吃亏", loc="left", fontsize=10.5)
fig.savefig(os.path.join(HERE, "results", "figure1.png"), dpi=220, bbox_inches="tight", facecolor="white")
