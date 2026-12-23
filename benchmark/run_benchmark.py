"""python run_benchmark.py   -> results/results.json and results/summary.txt (synthetic data)"""
import json, os, time
import numpy as np
from core import *

HERE = os.path.dirname(os.path.abspath(__file__))
SEED, W_MAIN, W_GRID, W_ROB, RHO = 20261222, 20000, 4000, 10000, 0.4
t0, R, LINES = time.time(), {}, []


def say(*a):
    s = " ".join(str(x) for x in a); LINES.append(s); print(s, flush=True)


# ================= (a) simulator =================
say("== (a) 模拟器对不对")
rng = np.random.default_rng(SEED)
a = {}
n, p = 24, 0.289
exact = count_pmf(n, p, 0.0)
quad = count_pmf(n, p, 1e-12)
mc = np.zeros(n + 1); Wmc = 200000
y = rng.standard_normal((Wmc, n)) > -ndtri(p)
mc = np.bincount(y.sum(1), minlength=n + 1) / Wmc
se = np.sqrt(np.maximum(exact * (1 - exact), 1e-9) / Wmc)
keep = exact * Wmc >= 10
a["a1_quad_err"] = float(np.abs(quad - exact).max())
a["a1_mc_max_z"] = float((np.abs(mc - exact) / se)[keep].max())
a["a2_rho_near_1_P_any"] = float(1 - count_pmf(n, p, 0.9999)[0]); a["a2_target"] = p
en = {}
for r in (0.0, 0.2, 0.4, 0.8):
    w = make_worlds(np.random.default_rng(SEED + 1), 40000, r)
    fixed = w["y"][:, :8].sum(1) - w["p"][:, :8].sum(1)      # fixed list of 8 projects, two mechanisms
    en[r] = (float(fixed.mean()), float(fixed.mean() / (fixed.std() / 200)), float((w["y"][:, :8].sum(1) == 0).mean()))
a["a3_fixed_list_mean_error_z_Pzero"] = en
t1 = count_pmf(150, 0.05, 0.0)
mine = [100 * (1 - t1[:k].sum()) for k in range(1, 6)]
paper = [99.95, 99.59, 98.18, 94.52, 87.44]
a["a4_lo2021_table1"] = dict(mine=[round(v, 2) for v in mine], paper=paper)
a["a5_lo2021_fig5"] = {str(r): dict(mine=round(100 * (1 - count_pmf(150, 0.05, r)[:3].sum()), 1), paper=q)
                       for r, q in ((0.1, 89.3), (0.4, 56.1), (0.8, 22.9))}
DOR = [("P", .1, 0, 242, 1000), ("D", .1, 1, 198, 905), ("D", .1, 3, 232, 905), ("D", .1, 10, 244, 956),
       ("P", .3, 0, 242, 1000), ("D", .3, 1, 257, 577), ("D", .3, 3, 306, 670), ("D", .3, 10, 318, 670),
       ("P", .5, 0, 243, 1000), ("D", .5, 1, 341, 453), ("D", .5, 3, 408, 453), ("D", .5, 10, 421, 555),
       ("P", .7, 0, 242, 1000), ("D", .7, 1, 439, 433), ("D", .7, 3, 528, 433), ("D", .7, 10, 544, 433),
       ("P", .9, 0, 241, 1000), ("D", .9, 1, 585, 305), ("D", .9, 3, 689, 305), ("D", .9, 10, 717, 305)]
rows = []
for kind, r, G, v, inv in DOR:
    m = dorado(rho=r, G=max(G, 1), parallel=kind == "P")
    rows.append(dict(kind=kind, rho=r, G=G, npv=round(m[0], 1), paper_npv=v, inv=round(m[1], 1), paper_inv=inv, ns=round(m[2], 2)))
a["a6_dorado"] = rows
a["a6_max_npv_err"] = max(abs(x["npv"] - x["paper_npv"]) for x in rows)
a["a6_max_inv_err"] = max(abs(x["inv"] - x["paper_inv"]) for x in rows)
a["pass"] = dict(a1=a["a1_quad_err"] < 1e-6 and a["a1_mc_max_z"] < 4, a2=abs(a["a2_rho_near_1_P_any"] - p) < .01,
                 a3=all(abs(v[1]) < 4 for v in en.values()), a4=max(abs(x - y) for x, y in zip(mine, paper)) < .01,
                 a5=all(abs(v["mine"] - v["paper"]) < 1 for v in a["a5_lo2021_fig5"].values()),
                 a6=a["a6_max_npv_err"] <= 3 and a["a6_max_inv_err"] <= 3)
for k, v in a.items():
    if k != "a6_dorado": say(k, v)
R["a"] = a

# ================= (b) belief update =================
say("\n== (b) 信念更新")
b = {}
zg, wg = grid(201, 6.0)


def posterior(p_target, p_seen, outcome, rho):
    """outcome: 1 success, 0 biological failure, None = stalled / no information"""
    x = wg.copy()
    for ps, o in zip(p_seen, outcome):
        if o is not None:
            q = cond_p(ps, rho, zg); x = x * (q if o else 1 - q)
    return float((x * cond_p(p_target, rho, zg)).sum() / x.sum())


pr = posterior(.289, [], [], RHO)
b["prior"] = pr
b["after_1_2_3_failures"] = [posterior(.289, [.289] * k, [0] * k, RHO) for k in (1, 2, 3)]
b["after_1_success"] = posterior(.289, [.289], [1], RHO)
b["after_enrolment_stall_change"] = posterior(.289, [.289], [None], RHO) - pr


def calib(rho_true, models, W=40000, seed=5):
    w = make_worlds(np.random.default_rng(SEED + seed), W, rho_true, mechs=1)
    P, Y, S = w["p"], w["y"], w["stall"]
    zc, wc = grid(41, 5.0); out = {}; target = Y[:, 3].astype(float)
    pred = {"不更新": P[:, 3], "知道机制好坏(下界)": w["known_mech"][:, 3]}
    for name, (r, wrong) in models.items():
        q = cond_p(P[:, :, None], r, zc); x = np.tile(wc, (W, 1))
        for j in range(3):
            lik = np.where(Y[:, j, None], q[:, j], 1 - q[:, j])
            alt = (1 - q[:, j]) if wrong else 1.0
            x = x * np.where(S[:, j, None], alt, lik)
        pred[name] = (x * q[:, 3]).sum(1) / x.sum(1)
    base = (pred["不更新"] - target) ** 2
    for k, v in pred.items():
        s = (v - target) ** 2
        vc = v - v.mean(); slope = float((vc * target).sum() / (vc * vc).sum())
        d = paired(s, base)
        out[k] = dict(brier=float(s.mean()), diff_vs_no_update=[float(u) for u in d], slope=slope, bias=float(v.mean() - target.mean()))
    return out


mods = {"更新 rho=0.4": (.4, False), "更新 rho=0.8": (.8, False), "招募受阻当失败": (.4, True)}
b["calib_true_0.4"] = calib(.4, mods)
b["calib_true_0"] = calib(1e-9, mods)
for k, v in b.items():
    if isinstance(v, dict):
        say(k)
        for kk, vv in v.items(): say("   ", kk, {x: (np.round(z, 5).tolist()) for x, z in vv.items()})
    else: say(k, np.round(v, 4))
c4, c0 = b["calib_true_0.4"]["更新 rho=0.4"], b["calib_true_0"]["更新 rho=0.4"]
b["pass"] = dict(b1=b["after_1_2_3_failures"][0] < pr < b["after_1_success"], b2=b["after_enrolment_stall_change"] == 0,
                 b3=c4["diff_vs_no_update"][2] < 0 and .95 <= c4["slope"] <= 1.05, b4=c0["diff_vs_no_update"][1] > 0)
say("pass", b["pass"]); R["b"] = b

# ================= (c) allocation =================
say("\n== (c) 分配策略（合成数据）")
c = {}


def table(res):
    return {k: dict(P_any=float((v["n"] > 0).mean()), E_n=float(v["n"].mean()), P_le1=float((v["n"] <= 1).mean()),
                    sd=float(v["n"].std()), depleted=float(v["depleted"].mean()), dead_money=float(v["dead_money"].mean()),
                    started=float(v["started"].mean())) for k, v in res.items()}


def compare(x, y):
    return dict(P_any=[float(u) for u in paired(x["n"] > 0, y["n"] > 0)], E_n=[float(u) for u in paired(x["n"], y["n"])])


w = make_worlds(np.random.default_rng(SEED + 10), W_MAIN, RHO)
res = {k: run_policy(w, k, RHO) for k in POLICIES}
c["main"] = table(res)
c["D_vs"] = {k: compare(res["D"], res[k]) for k in "ABRCLM"}
c["D_and_C_same_any_in_every_world"] = bool(((res["D"]["n"] > 0) == (res["C"]["n"] > 0)).all())
c["R_vs_B"] = compare(res["R"], res["B"]); c["C_vs_B"] = compare(res["C"], res["B"]); c["L_vs_B"] = compare(res["L"], res["B"])
say("策略  P(>=1)  E[n]  P(<=1)  SD  预算耗尽  死机制花费  启动数")
for k, v in c["main"].items():
    say(k, POLICIES[k], *[f"{v[x]:.3f}" for x in ("P_any", "E_n", "P_le1", "sd", "depleted", "dead_money", "started")])
for k, v in list(c["D_vs"].items()) + [("R-B", c["R_vs_B"]), ("C-B", c["C_vs_B"]), ("L-B", c["L_vs_B"])]:
    say(("D-" + k) if len(k) == 1 else k, "dP", np.round(np.array(v["P_any"]) * 100, 2), "百分点  dE", np.round(v["E_n"], 3))

say("\n-- 真实 rho（行）x 假设 rho（列）：D 减 B，P(>=1) 百分点 / E[n]")
GR = [0, .2, .4, .6, .8]; grid_out = []
for rt in GR:
    w = make_worlds(np.random.default_rng(SEED + 20), W_GRID, rt)
    base = {k: run_policy(w, k) for k in "ABRM"}
    row = []
    for ra in GR:
        d = compare(run_policy(w, "D", ra), base["B"]); row.append(d)
    grid_out.append(dict(rho_true=rt, D_minus_B=row, base=table(base), R_minus_B=compare(base["R"], base["B"])))
    say(rt, " | ".join(f"{100*x['P_any'][0]:+.1f}/{x['E_n'][0]:+.2f}" for x in row),
        "| R-B", f"{100*grid_out[-1]['R_minus_B']['P_any'][0]:+.1f}/{grid_out[-1]['R_minus_B']['E_n'][0]:+.2f}",
        "| B 水平", f"{100*grid_out[-1]['base']['B']['P_any']:.1f}/{grid_out[-1]['base']['B']['E_n']:.2f}")
c["misspec_rho"] = dict(assumed=GR, rows=grid_out)

say("\n-- 其他设错（真实 rho=0.4），各项为 D-B 与 D-R")
w = make_worlds(np.random.default_rng(SEED + 30), W_ROB, RHO); rob = {}
B, Rr = run_policy(w, "B"), run_policy(w, "R")
lab = lambda e: dict(label_error=e, rng=np.random.default_rng(SEED + 31))
for name, kw in {"基准": {}, "标签错25%": lab(.25), "标签错50%": lab(.5), "标签错100%": lab(1.0),
                 "招募受阻当失败": dict(stall_as_failure=True)}.items():
    d = run_policy(w, "D", RHO, **kw)
    # R also relies on the mechanism labels, so it gets the same wrong labels
    r_ = run_policy(w, "R", RHO, **lab(kw["label_error"])) if "label_error" in kw else Rr
    rob[name] = dict(vs_B=compare(d, B), vs_R=compare(d, r_), R_vs_B=compare(r_, B))
x = {k: run_policy(w, k, RHO, p_noise=.10) for k in "DBR"}
rob["p估计带10点噪声"] = dict(vs_B=compare(x["D"], x["B"]), vs_R=compare(x["D"], x["R"]))
wg2 = make_worlds(np.random.default_rng(SEED + 32), W_ROB, RHO, rho_global=.1)
x = {k: run_policy(wg2, k, RHO) for k in "DBR"}
rob["漏掉全局相关0.1"] = dict(vs_B=compare(x["D"], x["B"]), vs_R=compare(x["D"], x["R"]))
for k, v in rob.items():
    say(k, "D-B", np.round(100 * np.array(v["vs_B"]["P_any"]), 1), np.round(v["vs_B"]["E_n"], 2),
        " D-R", np.round(100 * np.array(v["vs_R"]["P_any"]), 1), np.round(v["vs_R"]["E_n"], 2))
c["robust"] = rob

say("\n-- 预算敏感性：P(>=1) / E[n]"); bud = {}
w = make_worlds(np.random.default_rng(SEED + 40), W_GRID, RHO)
for bb, cap in ((4, 2), (8, 3), (12, 4), (16, 5)):
    x = {k: run_policy(w, k, RHO, budget=bb, cap=cap) for k in "ABRCLDM"}
    bud[bb] = dict(table=table(x), D_vs_B=compare(x["D"], x["B"]), D_vs_R=compare(x["D"], x["R"]))
    say(bb, " ".join(f"{k}:{100*v['P_any']:.1f}/{v['E_n']:.2f}" for k, v in bud[bb]["table"].items()),
        "D-B", np.round(100 * np.array(bud[bb]["D_vs_B"]["P_any"]), 1))
c["budget"] = bud

say("\n-- 小例子精确解（3 机制 x 4 项目，每轮 2 个，3 轮）：贪心规则离最优多远"); sm = {}
for r in (.2, .4, .8):
    sm[r] = {f"{g}_{u}": small_exact(r, goal=g, rule=u) for g in ("any", "count") for u in ("optimal", "D", "L")}
    say(r, {k: round(v, 4) for k, v in sm[r].items()})
c["small_exact"] = sm
R["c"] = c
R["seconds"] = round(time.time() - t0, 1)
say("\n用时（秒）", R["seconds"])
json.dump(R, open(os.path.join(HERE, "results", "results.json"), "w"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
open(os.path.join(HERE, "results", "summary.txt"), "w").write("\n".join(LINES) + "\n")
