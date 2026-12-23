"""README question 1: ten candidates rely on the same hypothesis. How much risk is really spread?

Ten synthetic projects, each with success probability 28.9%, are split evenly over 1, 2, 5 or 10 targets.
Projects on one target share a latent correlation rho; different targets are independent.

"Worth how many independent projects" = the n for which n independent projects have the same chance
of at least one success:   1 - (1 - p)^n = P(at least one)

Everything is integrated numerically (no sampling error), then checked against a simulation that does not
use the integration. Exploratory: not part of the pre-specified criteria in CRITERIA.md.
All projects are synthetic. No real drug, no efficacy prediction, no investment advice.
"""
import json
import os
from statistics import NormalDist
import numpy as np
from core import count_pmf

N, P, W, SEED = 10, 0.289, 400_000, 20261224
RHOS, TARGETS = (0.0, 0.2, 0.4, 0.6, 0.8), (1, 2, 5, 10)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "diversification.json")


def exact(targets, rho):
    one = count_pmf(N // targets, P, rho)
    pmf = np.array([1.0])
    for _ in range(targets):
        pmf = np.convolve(pmf, one)
    k = np.arange(N + 1)
    mean = float((k * pmf).sum())
    none = float(pmf[0])
    return dict(targets=targets, rho=rho, p_any=1 - none, mean=mean,
                sd=float(np.sqrt(((k - mean) ** 2 * pmf).sum())),
                worth_independent=float(np.log(none) / np.log(1 - P)))


def simulate(rng, targets, rho):
    """Direct simulation: draw a factor per target and a shock per project."""
    per = N // targets
    lat = (np.sqrt(rho) * rng.standard_normal((W, targets, 1))
           + np.sqrt(1 - rho) * rng.standard_normal((W, targets, per)))
    n = (lat < NormalDist().inv_cdf(P)).sum((1, 2))
    return float((n >= 1).mean()), float(n.mean())


def main():
    rng, rows, worst = np.random.default_rng(SEED), [], 0.0
    for t in TARGETS:
        for rho in RHOS:
            r = exact(t, rho)
            p_any, _ = simulate(rng, t, rho)
            z = (p_any - r["p_any"]) / np.sqrt(r["p_any"] * (1 - r["p_any"]) / W)
            worst = max(worst, abs(z))
            rows.append(dict(r, p_any_simulated=p_any, z=float(z)))
            print(f"targets={t:2d} rho={rho:.1f}  P(>=1) {100 * r['p_any']:5.1f}%  E[n] {r['mean']:.2f}  "
                  f"SD {r['sd']:.2f}  worth {r['worth_independent']:4.1f} independent projects")
    assert worst < 4, f"integration and simulation disagree (z = {worst:.1f})"
    assert all(abs(r["mean"] - N * P) < 1e-6 for r in rows)
    print(f"largest gap to the simulation: {worst:.1f} standard errors")
    json.dump(dict(projects=N, p=P, worlds=W, seed=SEED, max_z=worst, rows=rows), open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
