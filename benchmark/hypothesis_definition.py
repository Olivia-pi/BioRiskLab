"""What counts as "the same hypothesis": same target, or same target AND same indication?

24 synthetic projects = 6 targets x 2 indications x 2 projects. Total latent correlation is 0.4 for two
projects that share target and indication. `share` is the part of it that already comes from the target:
    share = 1    only the target matters          (two indications of one target fail together)
    share = 0    only target + indication matters (another indication says nothing)
Strategy D is run twice on the same worlds, grouping by target or by target + indication.

Exploratory: written after the main benchmark, not part of the pre-specified criteria in CRITERIA.md.
All projects are synthetic. No real drug, no efficacy prediction, no investment advice.
"""
import json
import os
import numpy as np
from core import ndtri, paired, run_policy

W, RHO, SEED = 20000, 0.4, 20261224
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "hypothesis_definition.json")


def worlds(rng, share):
    p = 0.289 + 0.06 * rng.standard_normal((W, 6, 1, 1)) + 0.04 * rng.standard_normal((W, 6, 2, 2))
    p = np.clip(p, 0.08, 0.60)
    target, cell = rng.standard_normal((W, 6, 1, 1)), rng.standard_normal((W, 6, 2, 1))
    lat = (np.sqrt(RHO * share) * target + np.sqrt(RHO * (1 - share)) * cell
           + np.sqrt(1 - RHO) * rng.standard_normal((W, 6, 2, 2)))
    f = lambda a: a.reshape(W, 24)
    return dict(p=f(p), y=f(lat > -ndtri(p)), stall=rng.random((W, 24)) < 0.2, known_mech=f(p),
                rand=rng.random((W, 24)), noise=np.zeros((W, 24)))


def main():
    rows = []
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        w = worlds(np.random.default_rng(SEED), share)
        by_target = run_policy(dict(w, mechs=6, per=4), "D", RHO)["n"]
        by_cell = run_policy(dict(w, mechs=12, per=2), "D", RHO)["n"]
        ranked = run_policy(dict(w, mechs=6, per=4), "B", RHO)["n"]
        r = dict(share=share)
        for k, n in (("ranked", ranked), ("by_target", by_target), ("by_target_indication", by_cell)):
            r[k] = dict(p_any=float((n >= 1).mean()), mean=float(n.mean()))
        r["target_minus_indication"] = dict(
            p_any_points=[100 * float(v) for v in paired(by_target >= 1, by_cell >= 1)],
            mean=[float(v) for v in paired(by_target, by_cell)])
        rows.append(r)
        d = r["target_minus_indication"]
        print(f"share={share:4.2f}  E[n] ranked {r['ranked']['mean']:.3f}  target {r['by_target']['mean']:.3f}  "
              f"target+indication {r['by_target_indication']['mean']:.3f}  diff {np.round(d['mean'], 3)}  "
              f"P(>=1) diff {np.round(d['p_any_points'], 2)}")
    json.dump(dict(worlds=W, rho=RHO, seed=SEED, rows=rows), open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
