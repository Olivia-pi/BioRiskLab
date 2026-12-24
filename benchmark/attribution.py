"""Which failures should count against the target?

A project can fail because the target hypothesis is wrong, or for another reason (recruitment never
completed, the molecule itself is toxic or badly absorbed). Only the first kind says something about the
other projects on the same target. Three ways to get this wrong or right:
    blame     share of "other" failures wrongly counted against the target
    excuse    share of real target failures wrongly explained away as "other"
    discount  do not judge single cases; count every failure, but at a weight that allows for "other"

24 synthetic projects (6 targets x 4), strategy D, latent correlation 0.4, budget and rounds as in
run_benchmark.py. `share` is the share of failures that are not the target's fault. The overall success
rate per project is held near 28.9% for every share. All ways are run on the same worlds.

Exploratory: written after the main benchmark, not part of the pre-specified criteria in CRITERIA.md.
All projects are synthetic. No real drug, no efficacy prediction, no investment advice.

python attribution.py          experiment, then checks (about 2-3 minutes)
"""
import json
import math
import os
import random
import sys
from statistics import NormalDist
import numpy as np
from core import cond_p, grid, make_worlds, paired, run_policy

W, RHO, P, SEED = 60000, 0.4, 0.289, 20261225
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "attribution.json")
LEVELS, SHARES = (0.25, 0.5, 0.75, 1.0), (0.15, 0.30, 0.45)


def p_other(share):
    """P(project ends for another reason) such that this is `share` of all failures."""
    return share * (1 - P)


def worlds(share, n=W, seed=SEED):
    rng = np.random.default_rng(seed)
    f = p_other(share)
    w = make_worlds(rng, n, RHO, p0=P / (1 - f))
    w["other"], w["u_reason"] = rng.random((n, 24)) < f, rng.random((n, 24))
    return w


def ways(share):
    out = {"right": {}}
    out.update({f"blame_{e:g}": dict(blame=e) for e in LEVELS})
    out.update({f"excuse_{e:g}": dict(excuse=e) for e in LEVELS})
    out["discount"] = dict(discount=p_other(share))
    return out


def experiment():
    rows = []
    for share in SHARES:
        w = worlds(share)
        res = {k: run_policy(w, "D", RHO, **kw)["n"] for k, kw in ways(share).items()}
        res["never_update"] = run_policy(w, "C", RHO)["n"]
        won = w["y"] & ~w["other"]
        r = dict(share=share, p_other=p_other(share), success_rate=float(won.mean()),
                 share_realised=float(w["other"].sum() / (~won).sum()),
                 mean={k: float(v.mean()) for k, v in res.items()},
                 p_any={k: float((v >= 1).mean()) for k, v in res.items()},
                 loss={k: [float(x) for x in paired(v, res["right"])] for k, v in res.items() if k != "right"},
                 blame_minus_excuse=[float(x) for x in paired(res["blame_1"], res["excuse_1"])],
                 discount_minus_blame=[float(x) for x in paired(res["discount"], res["blame_1"])])
        rows.append(r)
        print(f"\nshare {share:.2f} (realised {r['share_realised']:.3f}), success rate {r['success_rate']:.3f}, "
              f"right attribution E[n] {r['mean']['right']:.3f}")
        for k, v in r["loss"].items():
            print(f"  {k:13s} E[n] {r['mean'][k]:.3f}  vs right {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]  P(>=1) {r['p_any'][k]:.3f}")
    return rows


# ---------- checks ----------
def check_belief(share=0.30, n=4_000_000):
    """Success odds of a second project after the first one failed: formula against plain simulation."""
    f, rng = p_other(share), np.random.default_rng(7)
    p = P / (1 - f)
    c = NormalDist().inv_cdf(p)
    M = rng.standard_normal(n)
    y1, y2 = [c + math.sqrt(RHO) * M + math.sqrt(1 - RHO) * rng.standard_normal(n) > 0 for _ in range(2)]
    o1, o2 = rng.random(n) < f, rng.random(n) < f
    z, wt = grid(4001, 9.0)
    q = cond_p(p, RHO, z)
    form = lambda like: float((wt * like * q).sum() / (wt * like).sum() * (1 - f))
    s2, out = y2 & ~o2, []
    for name, cond, like in (("first failed, target's fault", ~y1 & ~o1, 1 - q),
                             ("first failed, other reason", o1, np.ones_like(q)),
                             ("first failed, reason unknown", ~(y1 & ~o1), 1 - (1 - f) * q)):
        sim, ref = float(s2[cond].mean()), form(like)
        se = math.sqrt(ref * (1 - ref) / cond.sum())
        out.append(dict(case=name, formula=ref, simulated=sim, z=(sim - ref) / se, ok=abs(sim - ref) < 4 * se))
    return out


def check_second(share=0.30, n=10000):
    """Second implementation of strategy D, standard library only, one world at a time, own random numbers."""
    nd, rnd, f = NormalDist(), random.Random(424242), p_other(share)
    phi = lambda x: 0.5 * math.erfc(-x / math.sqrt(2))
    nodes = [(-4 + .32 * i, math.exp(-(-4 + .32 * i) ** 2 / 2)) for i in range(26)]
    sr, se = math.sqrt(RHO), math.sqrt(1 - RHO)

    def world():
        ps = []
        for g in range(6):
            shift, m = rnd.gauss(0, .06), rnd.gauss(0, 1)
            for _ in range(4):
                p = min(.60, max(.08, P / (1 - f) + shift + rnd.gauss(0, .04)))
                c = nd.inv_cdf(p)
                target_ok, other = c + sr * m + se * rnd.gauss(0, 1) > 0, rnd.random() < f
                ps.append(dict(g=g, win=target_ok and not other, other=other, stall=rnd.random() < .2,
                               q=[phi((c + sr * z) / se) for z, _ in nodes]))
        return ps

    def play(ps, way):
        wt = [[w for _, w in nodes] for _ in range(6)]
        money, wins, waiting, left = 8.0, 0, [], list(range(24))
        for _ in range(4):
            late = []
            for i in waiting:
                if money >= .5:
                    money -= .5
                    late.append(i)
            ww = [list(x) for x in wt]
            def pretend_failed(i):
                if wins == 0:
                    ww[ps[i]["g"]] = [a * (1 - b) for a, b in zip(ww[ps[i]["g"]], ps[i]["q"])]
            for i in late:
                pretend_failed(i)
            fresh = []
            for _ in range(3):
                if money < 1 or not left:
                    break
                best = max(left, key=lambda i: sum(a * b for a, b in zip(ww[ps[i]["g"]], ps[i]["q"])) / sum(ww[ps[i]["g"]]))
                left.remove(best)
                fresh.append(best)
                money -= 1
                pretend_failed(best)
            waiting = [i for i in fresh if ps[i]["stall"]]
            for i in late + [i for i in fresh if not ps[i]["stall"]]:
                x = ps[i]
                if x["win"]:
                    wins += 1
                    like = x["q"]
                elif way == "discount":
                    like = [1 - (1 - f) * b for b in x["q"]]
                elif way == "blame_1" or (way == "right" and not x["other"]):
                    like = [1 - b for b in x["q"]]
                else:                                # other reason, or everything explained away
                    continue
                wt[x["g"]] = [a * b for a, b in zip(wt[x["g"]], like)]
        return wins

    names = ("right", "blame_1", "excuse_1", "discount")
    acc = {k: [] for k in names}
    for _ in range(n):
        ps = world()
        for k in names:
            acc[k].append(play(ps, k))
    return acc


def compare_second(rows, share=0.30):
    acc, r = check_second(share), next(x for x in rows if x["share"] == share)
    n, out = len(acc["right"]), []
    for k, v in acc.items():
        d = np.array(v, float) if k == "right" else np.array(v, float) - np.array(acc["right"], float)
        ref = r["mean"]["right"] if k == "right" else r["loss"][k][0]
        se = d.std(ddof=1) * math.sqrt(1 / n + 1 / W)
        out.append(dict(quantity="E[n], right" if k == "right" else f"{k} minus right", second=float(d.mean()),
                        main=ref, z=float((d.mean() - ref) / se), ok=bool(abs(d.mean() - ref) < 3 * se)))
    return out


def check_core():
    """With no 'other' failures the new options must change nothing, bit for bit."""
    w = make_worlds(np.random.default_rng(1), 4000, RHO)
    a = run_policy(w, "D", RHO)["n"]
    w["other"], w["u_reason"] = np.zeros((4000, 24), bool), np.random.default_rng(2).random((4000, 24))
    return all(np.array_equal(a, run_policy(w, "D", RHO, **kw)["n"]) for kw in ({}, dict(blame=1.0), dict(discount=0.0)))


def main():
    rows = experiment()
    checks = dict(core_unchanged=check_core(), belief=check_belief(), second=compare_second(rows))
    print("\ncore unchanged without other failures:", checks["core_unchanged"])
    for c in checks["belief"]:
        print(f"  belief  {c['case']:30s} formula {c['formula']:.4f}  simulated {c['simulated']:.4f}  z {c['z']:+.1f}  {c['ok']}")
    for c in checks["second"]:
        print(f"  second  {c['quantity']:30s} second {c['second']:+.4f}  main {c['main']:+.4f}  z {c['z']:+.1f}  {c['ok']}")
    ok = checks["core_unchanged"] and all(c["ok"] for c in checks["belief"] + checks["second"])
    print("ALL CHECKS PASS" if ok else "CHECK FAILED")
    json.dump(dict(worlds=W, rho=RHO, seed=SEED, rows=rows, checks=checks, all_ok=ok), open(OUT, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
