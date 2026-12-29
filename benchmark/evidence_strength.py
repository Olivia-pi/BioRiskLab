"""How far should one result move the other projects on the same target: not at all, partly, or fully?

One formula covers all three. A result y of a project whose prior success chance is p counts as
    w * P(y | target quality) + (1 - w) * P(y)
w = 0 ignores it, w = 1 takes it at face value. Same formula as demo/sequential.js.

Part (a) uses public outcomes with the same held-out targets as real_data_pilot.py.
Part (b) is synthetic: each result reflects the target only with probability r, and w may be set wrongly.
Criteria were written first: CRITERIA_evidence_strength.md. Not a statement about any drug.

python evidence_strength.py      (about 30 seconds, downloads about 3 MB once)
"""
import json
import os
import sys
import numpy as np
from core import cond_p, grid, ndtri
from real_data_pilot import rows

HERE = os.path.dirname(os.path.abspath(__file__))
WS = np.round(np.arange(0, 1.01, .1), 1)


# ---------- (a) real outcomes ----------
def real(seed=1, boot=2000, one_target_only=True):
    d = rows(one_target_only)
    genes = sorted({g for g, _, _ in d})
    rng = np.random.default_rng(seed)
    train = {g for g, u in zip(genes, rng.random(len(genes))) if u < .5}
    tr = [x for x in d if x[0] in train]
    m, rate = np.mean([y for _, _, y in tr]), {}
    for a in {x[1] for x in d}:
        ys = [y for _, b, y in tr if b == a]
        rate[a] = (sum(ys) + 20 * m) / (len(ys) + 20)
    by = {}
    for g, a, y in d:
        by.setdefault(g, []).append((rate[a], y))
    by = {g: np.array(v).T for g, v in by.items() if len(v) > 1}
    z, wt = grid(61, 5.0)

    def full_likelihood(p, y, rho):
        q = cond_p(p[:, None], rho, z)
        return q, np.where(y[:, None] > 0, q, 1 - q)

    # strength of the link between projects on one target, from the training half only
    rhos = np.round(np.arange(0, .96, .05), 2)
    fit = [sum(np.log((wt * full_likelihood(*by[g], max(r, 1e-9))[1].prod(0)).sum()) for g in by if g in train)
           for r in rhos]
    rho = float(rhos[int(np.argmax(fit))])

    def predict(g, w):
        """each project predicted from the target's other projects"""
        p, y = by[g]
        q, L = full_likelihood(p, y, max(rho, 1e-9))
        L = w * L + (1 - w) * np.where(y > 0, p, 1 - p)[:, None]
        out = []
        for i in range(len(y)):
            x = wt * np.delete(L, i, 0).prod(0)
            out.append((x * q[i]).sum() / x.sum())
        return np.clip(out, 1e-6, 1 - 1e-6)

    def logloss(v, y):
        return -(y * np.log(v) + (1 - y) * np.log(1 - v))

    train_loss = [sum(logloss(predict(g, w), by[g][1]).sum() for g in by if g in train) for w in WS]
    tuned = float(WS[int(np.argmin(train_loss))])

    held = [g for g in by if g not in train]
    size = np.array([len(by[g][1]) for g in held], float)
    ways = dict(none=0.0, half=0.5, tuned=tuned, full=1.0)
    sq = {k: np.array([((predict(g, w) - by[g][1]) ** 2).sum() for g in held]) for k, w in ways.items()}
    ll = {k: np.array([logloss(predict(g, w), by[g][1]).sum() for g in held]) for k, w in ways.items()}
    r2 = np.random.default_rng(seed + 1000)
    pick = [r2.integers(0, len(held), len(held)) for _ in range(boot)]

    def diff(t, a, b):
        x = t[a] - t[b]
        s = [x[i].sum() / size[i].sum() for i in pick]
        return [float(x.sum() / size.sum()), *(float(v) for v in np.percentile(s, [2.5, 97.5]))]

    curve = [float(sum(((predict(g, w) - by[g][1]) ** 2).sum() for g in held) / size.sum()) for w in WS]
    pairs = (("full", "none"), ("half", "none"), ("half", "full"), ("tuned", "full"))
    return dict(seed=seed, rho=rho, tuned_w=tuned, heldout_targets=len(held), heldout_pairs=int(size.sum()),
                brier={k: float(v.sum() / size.sum()) for k, v in sq.items()},
                logloss={k: float(v.sum() / size.sum()) for k, v in ll.items()},
                brier_diff={f"{a}-{b}": diff(sq, a, b) for a, b in pairs},
                logloss_diff={f"{a}-{b}": diff(ll, a, b) for a, b in pairs},
                curve={f"{w:g}": v for w, v in zip(WS, curve)})


# ---------- (b) synthetic: unreliable results ----------
LEVELS = (0.0, .25, .5, .75, 1.0)
EQUAL = dict(target=[0, 0, 0, 0, 1, 1, 2, 2, 3, 3], seen=[0, 1, 4], p=[.289] * 10)
DEMO = dict(target=[0, 0, 0, 0, 1, 1, 1, 2, 2, 3], seen=[0, 1, 4],       # the ten projects of demo/projects.js
            p=[.34, .33, .32, .31, .30, .28, .27, .27, .25, .24])


def synthetic(target, seen, p, n=200_000, rho=0.4, seed=20261229):
    target, p = np.array(target), np.array(p)
    rest = [i for i in range(10) if i not in seen]
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, 4))[:, target]
    y = np.sqrt(rho) * M + np.sqrt(1 - rho) * rng.standard_normal((n, 10)) > -ndtri(p)
    unrelated, u = rng.random((n, 10)) < p, rng.random((n, 10))
    tie = rng.random((n, len(rest)))                         # random order among equal scores, same for every w
    z, wt = grid(61, 5.0)
    q = cond_p(p[:, None], rho, z)

    def belief(j, told, w):
        """chance of project j given what we were told about the seen projects on the same target"""
        x = wt.copy()
        for i, ok in zip(seen, told):
            if target[i] == target[j]:
                x = x * (w * (q[i] if ok else 1 - q[i]) + (1 - w) * (p[i] if ok else 1 - p[i]))
        return float((x * q[j]).sum() / x.sum())

    patterns = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    hit, cells, calibration = y[:, rest], [], []
    for r in LEVELS:
        told = np.where(u < r, y, unrelated)[:, seen]
        code = told @ np.array([4, 2, 1])
        for w in LEVELS:
            pred = np.array([[belief(j, t, w) for j in rest] for t in patterns])[code]
            top = np.argsort(-(pred + 1e-9 * tie), 1)[:, :3]
            got = np.take_along_axis(hit, top, 1).sum(1)
            cells.append(dict(r=r, w=w, brier=float(((pred - hit) ** 2).mean()), advanced=float(got.mean()),
                              _b=((pred - hit) ** 2).mean(1), _a=got))
            if r == w:                                       # predicted chance against what happened
                for c in range(8):
                    s = code == c
                    for k, j in enumerate(rest):
                        if target[j] in target[seen]:
                            f, seen_rate = pred[s, k][0], hit[s, k].mean()
                            se = np.sqrt(f * (1 - f) / s.sum())
                            calibration.append(dict(r=r, told=patterns[c], project=j + 1, predicted=float(f),
                                                    simulated=float(seen_rate), z=float((seen_rate - f) / se)))
    for c in cells:                                          # against no update and full update, same worlds
        for name, w0 in (("none", 0.0), ("full", 1.0)):
            ref = next(x for x in cells if x["r"] == c["r"] and x["w"] == w0)
            for key, col in (("brier", "_b"), ("advanced", "_a")):
                d = c[col].astype(float) - ref[col]
                c[f"{key}_minus_{name}"] = [float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(n))]
    for c in cells:
        del c["_b"], c["_a"]
    return dict(worlds=n, p=p.tolist(), rho=rho, seed=seed, cells=cells, calibration=calibration)


def main():
    pilot = json.load(open(os.path.join(HERE, "results", "real_data_pilot.json")))
    a, a_all = real(), real(one_target_only=False)
    same = lambda x, k: (round(x["brier"]["none"], 4), round(x["brier"]["full"], 4)) == (
        pilot[k]["brier_area_only"], pilot[k]["brier_updated"])
    checks = dict(matches_pilot=same(a, "one_target_drugs_only") and same(a_all, "all_pairs"))
    print("(a) reproduces the pilot:", checks["matches_pilot"])
    if not checks["matches_pilot"]:
        sys.exit("stopped: does not reproduce the pilot")
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    for name, x in (("one-target drugs", a), ("all pairs", a_all)):
        print(f"  {name}: {x['heldout_pairs']} pairs on {x['heldout_targets']} held-out targets, rho {x['rho']}, "
              f"weight chosen on the other half {x['tuned_w']}")
        print("    Brier", {k: round(v, 4) for k, v in x["brier"].items()})
        for k, v in x["brier_diff"].items():
            print(f"    {k:11s} {f(v)}")
    others = [real(s, 200) for s in range(2, 7)]
    print("  other splits: weight chosen / Brier none, half, full")
    for o in others:
        print("   ", o["seed"], o["tuned_w"], *(f"{o['brier'][k]:.4f}" for k in ("none", "half", "full")))
    b, b2 = synthetic(**EQUAL), synthetic(**DEMO)
    for name, x in (("equal chances", b), ("the ten demo projects", b2)):
        print(f"(b) {name}. Rows: true reliability r. Columns: weight used 0, .25, .5, .75, 1")
        for key, d in (("brier", 5), ("advanced", 4)):
            print("   ", key)
            for r in LEVELS:
                print(f"    {r:4.2f} ", *(f"{c[key]:.{d}f}" for c in x["cells"] if c["r"] == r))
    zs = [abs(c["z"]) for x in (b, b2) for c in x["calibration"]]
    checks["calibrated_when_w_equals_r"] = max(zs) < 4
    bad = [next(c for c in x["cells"] if c["r"] == 0 and c["w"] == 1)["brier_minus_none"] for x in (b, b2)]
    checks["full_update_hurts_when_r_is_0"] = all(v[0] - v[1] > 0 for v in bad)
    print("checks", checks, f"largest |z| {max(zs):.1f} of {len(zs)}")
    json.dump(dict(real=a, real_all_pairs=a_all, real_other_splits=others, synthetic=b, synthetic_demo=b2, checks=checks),
              open(os.path.join(HERE, "results", "evidence_strength.json"), "w"), indent=1)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
