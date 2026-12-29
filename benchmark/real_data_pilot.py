"""Belief-update pilot on PUBLIC data (criterion b5). Not a statement about any drug.

Data: Minikel, Painter, Dong, Nelson (Nature 2024), github.com/ericminikel/genetic_support, CC BY 4.0.
      pp.tsv    highest phase reached by each target-indication pair added to Pharmaprojects since 2000
      indic.tsv therapy area of each indication
Question: knowing how the OTHER indications of the same target ended at phase II, do we predict this
one better than with the therapy-area average?   python real_data_pilot.py  (downloads about 3 MB once)
"""
import csv, json, os, sys, urllib.request
import numpy as np
from core import cond_p, grid

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://raw.githubusercontent.com/ericminikel/genetic_support/main/data/"


def load(name):
    path = os.path.join(HERE, "data", name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(URL + name, path)
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


area = {r["indication_mesh_id"]: (r["areas"].split(",")[0].strip() or "other") for r in load("indic.tsv")}
pairs = load("pp.tsv")


def rows(one_target_only):
    """y=1: went beyond phase II; y=0: all programmes ended at phase II. Active phase II pairs are left out."""
    out = []
    for r in pairs:
        if one_target_only:
            y = 1 if r["oto_ccat"] in ("Phase III", "Launched") else 0 if r["oto_hcat"] == "Phase II" else None
        else:
            y = {"TRUE": 1, "FALSE": 0}.get(r["succ_2_3"])
        if y is not None:
            out.append((r["gene"], area.get(r["indication_mesh_id"], "other"), y))
    return out


def run(one_target_only, seed=1, other_areas_only=False, placebo=False):
    d = rows(one_target_only)
    if placebo:                                              # break the link target -> outcome inside each area
        r0 = np.random.default_rng(99)
        for a in {x[1] for x in d}:
            idx = [i for i, x in enumerate(d) if x[1] == a]; ys = [d[i][2] for i in idx]
            for i, j in zip(idx, r0.permutation(len(idx))): d[i] = (d[i][0], a, ys[j])
    genes = sorted({g for g, _, _ in d})
    rng = np.random.default_rng(seed)
    train = {g for g, u in zip(genes, rng.random(len(genes))) if u < .5}
    tr = [x for x in d if x[0] in train]
    m = np.mean([y for _, _, y in tr]); rate = {}
    for a in {x[1] for x in d}:
        ys = [y for _, b, y in tr if b == a]
        rate[a] = (sum(ys) + 20 * m) / (len(ys) + 20)       # small areas shrink to the overall mean
    by, ar = {}, {}
    for g, a, y in d:
        by.setdefault(g, []).append((rate[a], y)); ar.setdefault(g, []).append(a)
    z, w = grid(61, 5.0)

    def lik(g, rho):
        p, y = np.array(by[g]).T
        q = cond_p(p[:, None], rho, z)
        return p, y, q, np.where(y[:, None] > 0, q, 1 - q)

    grid_rho = np.round(np.arange(0, .96, .05), 2); multi = [g for g in by if g in train and len(by[g]) > 1]
    ll = [sum(np.log((w * lik(g, max(r, 1e-9))[3].prod(0)).sum()) for g in multi) for r in grid_rho]
    rho = float(grid_rho[int(np.argmax(ll))])

    per_gene = []                                            # held-out targets with at least two pairs
    for g in by:
        if g in train or len(by[g]) < 2:
            continue
        p, y, q, L = lik(g, max(rho, 1e-9)); pred = []
        A = np.array(ar[g])
        if other_areas_only and len(set(ar[g])) < 2:
            continue
        for i in range(len(y)):                              # evidence = the target's other pairs
            use = (A != A[i]) if other_areas_only else (np.arange(len(y)) != i)
            x = w * L[use].prod(0)
            pred.append((x * q[i]).sum() / x.sum())
        pred = np.clip(pred, 1e-6, 1 - 1e-6)
        ce = lambda v: -(y * np.log(v) + (1 - y) * np.log(1 - v))
        per_gene.append([len(y), ((p - y) ** 2).sum(), ((pred - y) ** 2).sum(), ce(p).sum(), ce(pred).sum(), pred, y])
    T = np.array([x[:5] for x in per_gene], float)
    s = T.sum(0) / T[:, 0].sum()
    bs = []
    for _ in range(2000):
        t = T[rng.integers(0, len(T), len(T))].sum(0); bs.append([(t[2] - t[1]) / t[0], (t[4] - t[3]) / t[0]])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    P, Y = np.concatenate([x[5] for x in per_gene]), np.concatenate([x[6] for x in per_gene])
    c = P - P.mean(); slope = float((c * Y).sum() / (c * c).sum())
    bins = [(round(float(P[k].mean()), 3), round(float(Y[k].mean()), 3), len(k)) for k in np.array_split(np.argsort(P), 5)]
    return dict(pairs=len(d), targets=len(genes), overall_rate=round(float(np.mean([y for _, _, y in d])), 3), rho_hat=rho,
                heldout_targets=len(T), heldout_pairs=int(T[:, 0].sum()), brier_area_only=round(s[1], 4), brier_updated=round(s[2], 4),
                brier_diff_ci=[round(float(v), 4) for v in (s[2] - s[1], lo[0], hi[0])],
                logloss_diff_ci=[round(float(v), 4) for v in (s[4] - s[3], lo[1], hi[1])], calibration_slope=round(slope, 2), bins=bins)


if __name__ == "__main__":
    out = {"all_pairs": run(False), "one_target_drugs_only": run(True)}
    out["one_target_drugs_evidence_from_other_areas_only"] = run(True, other_areas_only=True)
    out["placebo_shuffled"] = run(True, placebo=True)
    out["split_seeds_brier_diff_oto"] = [run(True, s)["brier_diff_ci"][0] for s in range(2, 7)]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "real_data_pilot.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, json.dumps(v, ensure_ascii=False))
