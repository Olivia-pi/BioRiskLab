"""BioRiskLab benchmark core. numpy only. All projects are SYNTHETIC.

Outcome model (one-factor Gaussian copula inside each mechanism):
    latent_i = sqrt(rho)*M_mechanism + sqrt(1-rho)*eps_i,   success_i = latent_i > -Phi^{-1}(p_i)
rho is the correlation of the LATENT variables, not of the 0/1 outcomes.
"""
from math import comb
from statistics import NormalDist
import numpy as np


# ---------- normal cdf / quantile without scipy ----------
def ndtr(x):
    """Normal cdf (Numerical Recipes erfc Chebyshev fit, relative error ~1e-7)."""
    x = np.asarray(x, float)
    z = np.abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.5 * z)
    co = [0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807,
          -0.18628806, 0.09678418, 0.37409196, 1.00002368, -1.26551223]
    poly = np.zeros_like(t)
    for c in co:
        poly = poly * t + c
    tail = 0.5 * t * np.exp(-z * z + poly)
    return np.where(x > 0, 1.0 - tail, tail)


_G = np.linspace(-6, 6, 4001)
_P = np.array([NormalDist().cdf(v) for v in _G])


def ndtr_fast(x):
    """Table version for the big simulation arrays, absolute error < 4e-7."""
    return np.interp(x, _G, _P)


def ndtri(p):
    """Normal quantile by table lookup plus two Newton steps."""
    p = np.asarray(p, float)
    x = np.interp(p, _P, _G)
    for _ in range(2):
        x = x - (ndtr(x) - p) / (np.exp(-x * x / 2) / np.sqrt(2 * np.pi))
    return x


def grid(k=25, lim=4.5):
    """Uniform grid with normal weights (trapezoid rule, very accurate for smooth integrands)."""
    z = np.linspace(-lim, lim, k)
    w = np.exp(-z * z / 2)
    return z, w / w.sum()


def cond_p(p, rho, z):
    """P(success | mechanism factor = z)."""
    return ndtr((ndtri(p) + np.sqrt(rho) * z) / np.sqrt(1 - rho))


# ---------- (a) equicorrelated success counts ----------
def count_pmf(n, p, rho):
    k = np.arange(n + 1)
    c = np.array([comb(n, int(j)) for j in k], float)
    if rho == 0:
        return c * p ** k * (1 - p) ** (n - k)
    z, w = grid(4001, 9.0)
    q = np.clip(cond_p(p, rho, z), 1e-300, 1 - 1e-16)
    logc = np.log(c)
    return np.array([(w * np.exp(logc[j] + j * np.log(q) + (n - j) * np.log1p(-q))).sum() for j in k])


# ---------- (a) DORADO Table 1 (Chen, Kogan, Lo, Xu, Zhang 2026), Bellman eq. (6) ----------
def dorado(n=10, p=0.1, rho=0.3, G=3, cost=100.0, fv=2000.0, T=5, r=0.10, rf=0.01, parallel=False):
    z, w = grid(801, 8.0)
    q = np.clip(cond_p(p, rho, z), 1e-300, 1 - 1e-16)
    disc_fv, d = fv / (1 + r) ** T, 1 / (1 + rf) ** T
    memo = {}

    def solve(k, m):
        """returns (value, expected number started, expected successes) from state k successes in m trials"""
        if m == n:
            return 0.0, 0.0, 0.0
        if (k, m) in memo:
            return memo[k, m]
        post = w * q ** k * (1 - q) ** (m - k)
        post = post / post.sum()
        pm = (post * q).sum()
        best = None if parallel else (0.0, 0.0, 0.0)          # abandoning is worth 0
        for g in ([n] if parallel else range(1, min(G, n - m) + 1)):
            v, inv, ns = g * (pm * disc_fv - cost), float(g), g * pm
            for l in range(g + 1):
                pl = (post * comb(g, l) * q ** l * (1 - q) ** (g - l)).sum()
                a = solve(k + l, m + g)
                v, inv, ns = v + d * pl * a[0], inv + pl * a[1], ns + pl * a[2]
            if best is None or v > best[0]:
                best = (v, inv, ns)
        memo[k, m] = best
        return best

    v, inv, ns = solve(0, 0)
    return v, inv * cost, ns


# ---------- synthetic worlds ----------
def make_worlds(rng, W, rho, mechs=6, per=4, rho_global=0.0, q_stall=0.20,
                p0=0.289, sd_mech=0.06, sd_idio=0.04):
    p = p0 + sd_mech * rng.standard_normal((W, mechs, 1)) + sd_idio * rng.standard_normal((W, mechs, per))
    p = np.clip(p, 0.08, 0.60)
    glob, M = rng.standard_normal((W, 1, 1)), rng.standard_normal((W, mechs, 1))
    eps = rng.standard_normal((W, mechs, per))
    lat = np.sqrt(rho_global) * glob + np.sqrt(rho) * M + np.sqrt(1 - rho - rho_global) * eps
    return dict(p=p.reshape(W, -1), y=(lat > -ndtri(p)).reshape(W, -1),
                stall=(rng.random((W, mechs * per)) < q_stall),
                known_mech=cond_p(p, min(rho, 0.9999), M).reshape(W, -1),
                rand=rng.random((W, mechs * per)), noise=rng.standard_normal((W, mechs * per)),
                mechs=mechs, per=per)


POLICIES = dict(A="平均分配", B="按成功率排序", R="每机制轮流投", C="相关性·开头定死",
                L="只更新不分散", D="相关性+动态更新", M="上界:已知机制好坏", O="上界:已知全部结果")


def run_policy(world, policy, rho_assumed=0.4, budget=8.0, rounds=4, cap=3, stall_cost=0.5,
               label_error=0.0, p_noise=0.0, stall_as_failure=False, rng=None, chunk=4000,
               blame=0.0, excuse=0.0, discount=None):
    """Failures that are not the target's fault: give the world a boolean array `other` (project ended for
    another reason: recruitment, the molecule itself) and a uniform array `u_reason`. Then
      blame    = share of those failures wrongly counted against the target
      excuse   = share of real target failures wrongly waved off as "not the target"
      discount = if set, reasons are ignored and every failure is weighted as target failure with
                 probability (1-discount)*q instead of q, discount being P(other)"""
    W = world["p"].shape[0]
    parts = [_run({k: (v[s:s + chunk] if isinstance(v, np.ndarray) else v) for k, v in world.items()},
                  policy, rho_assumed, budget, rounds, cap, stall_cost, label_error, p_noise,
                  stall_as_failure, rng, blame, excuse, discount) for s in range(0, W, chunk)]
    return {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}


def _run(w, policy, rho, budget, rounds, cap, stall_cost, label_error, p_noise, stall_as_failure, rng,
         blame=0.0, excuse=0.0, discount=None):
    p_true, y, stall, G, H = w["p"], w["y"], w["stall"], w["mechs"], w["per"]
    other = w.get("other")
    if other is not None:
        y = y & ~other
    W, N = p_true.shape
    rows = np.arange(W)
    if policy == "O":                               # clairvoyant bound: cheapest true successes first
        n0, n1 = (y & ~stall).sum(1), (y & stall).sum(1)
        a = np.minimum(n0, int(budget))
        n = np.minimum(a + np.minimum(n1, np.floor((budget - a) / (1 + stall_cost))), cap * rounds)
        z0 = np.zeros(W)
        return dict(n=n.astype(float), depleted=z0, dead_money=z0, started=n.astype(float))

    # columns are ordered by ASSUMED mechanism; `perm` maps assumed slot -> real project
    perm = np.tile(np.arange(N), (W, 1))
    if label_error > 0:
        for i in range(W):
            idx = np.flatnonzero(rng.random(N) < label_error)
            perm[i, idx] = perm[i, rng.permutation(idx)]
    take = lambda a: np.take_along_axis(a, perm, 1)
    p, y, stall = take(p_true), take(y), take(stall)
    if other is not None:                           # which failures lower the odds of the same target
        other, u = take(other), take(w["u_reason"])
        counted = y | np.where(other, u < blame, u >= excuse) | (discount is not None)
    true_mech = perm // H
    p_hat = np.clip(p + p_noise * take(w["noise"]), 0.03, 0.80)

    learn, hedge = policy in "LD", policy in "CD"
    if learn or hedge:
        zg, wg = grid()
        rr = min(rho, 0.98)
        q = ndtr_fast((ndtri(p_hat)[:, :, None] + np.sqrt(rr) * zg) / np.sqrt(1 - rr)).reshape(W, G, H, -1)
    static = {"A": take(w["rand"]), "B": p_hat, "M": take(w["known_mech"])}.get(policy)
    if policy == "R":                               # best of each mechanism, then second best, ...
        pg = p_hat.reshape(W, G, H)
        rank = np.argsort(np.argsort(-pg, 2), 2)
        static = (p_hat - 10.0 * rank.reshape(W, N))

    UN, PEND, OK, BAD, HALT = 0, 1, 2, 3, 4         # project status
    st = np.zeros((W, N), int)
    money = np.full(W, float(budget))
    depleted, dead_money, started = np.zeros(W, bool), np.zeros(W), np.zeros(W)

    if learn or hedge:
        base = np.tile(wg, (W, G, 1))               # weights given everything REVEALED so far

    def rescore(ww, r=None, g=None):
        if r is None:
            return (np.einsum("wghk,wgk->wgh", q, ww) / ww.sum(-1)[:, :, None]).reshape(W, N)
        x = ww[r, g]
        return np.einsum("whk,wk->wh", q[r, g], x) / x.sum(-1)[:, None]

    for t in range(1, rounds + 1):
        old = st == PEND                            # stalled last round: pay extra, then report this round
        for j in np.flatnonzero(old.any(0)):
            can = old[:, j] & (money >= stall_cost)
            money[can] -= stall_cost
            st[old[:, j] & ~can, j] = HALT
        old &= st == PEND
        won = (st == OK).any(1)
        n_ok = np.stack([((st == OK) & (true_mech == g)).sum(1) for g in range(G)], 1)
        n_bad = np.stack([((st == BAD) & (true_mech == g)).sum(1) for g in range(G)], 1)
        # Weights used for this round's picks. When spreading, earlier picks without a result yet are
        # treated as failures: "if those fail, which project is the best remaining one?"
        if static is None:
            ww = base.copy()
            if policy == "D":
                for j in range(N):
                    r = np.flatnonzero((st[:, j] == PEND) & ~won)
                    ww[r, j // H] *= 1 - q[r, j // H, j % H]
            score = rescore(ww)
        else:
            score = static
        new = np.zeros((W, N), bool)
        for _ in range(cap):
            free = st == UN
            depleted |= free.any(1) & (money < 1)
            go = free.any(1) & (money >= 1)
            r = rows[go]
            c = np.argmax(np.where(free, score, -1e9), 1)[go]
            st[r, c] = PEND; new[r, c] = True
            money[r] -= 1; started[r] += 1
            g = true_mech[r, c]
            dead_money[r] += (n_bad[r, g] >= 2) & (n_ok[r, g] == 0)
            if hedge:                               # C always spreads; D spreads until the first success
                if policy == "D":
                    r, c = r[~won[r]], c[~won[r]]
                ww[r, c // H] *= 1 - q[r, c // H, c % H]
                score[r[:, None], (c // H)[:, None] * H + np.arange(H)] = rescore(ww, r, c // H)
        report = old | (new & ~stall)               # stalled new starts report next round
        st = np.where(report, np.where(y, OK, BAD), st)
        if policy == "C":
            base = ww
        elif learn:
            for j in range(N):
                r = np.flatnonzero(report[:, j] & (True if other is None else counted[:, j]))
                qq = q[r, j // H, j % H]
                if stall_as_failure:                # mistake on purpose: count a stall as a failure at once
                    r0 = np.flatnonzero(new[:, j] & stall[:, j]); base[r0, j // H] *= 1 - q[r0, j // H, j % H]
                    fresh = ~old[r, j]; r, qq = r[fresh], qq[fresh]
                base[r, j // H] *= np.where(y[r, j][:, None], qq, 1 - qq * (1 - (discount or 0.0)))
    return dict(n=(st == OK).sum(1).astype(float), depleted=depleted.astype(float),
                dead_money=dead_money, started=started)


def paired(a, b):
    """mean difference a-b with 95% interval, same worlds"""
    d = np.asarray(a, float) - np.asarray(b, float)
    h = 1.96 * d.std(ddof=1) / np.sqrt(d.size)
    return d.mean(), d.mean() - h, d.mean() + h


# ---------- small case solved exactly, to see how far the greedy rule is from optimal ----------
def small_exact(rho, p=0.289, mechs=3, per=4, cap=2, rounds=3, goal="count", rule="optimal"):
    """No stalls, equal p. goal: 'count' = expected successes, 'any' = P(at least one)."""
    z, w = grid(201, 6.0)
    q = cond_p(p, rho, z)
    memo = {}

    def post(s):
        x = w * q ** s[0] * (1 - q) ** (s[1] - s[0])
        return x / x.sum()

    def batches(s):
        out = [()]
        for (k, m) in s:
            out = [b + (g,) for b in out for g in range(per - m + 1) if sum(b) + g <= cap]
        return [b for b in out if sum(b) == cap]

    def greedy(s):
        b = [0] * mechs
        any_ok = any(k for k, _ in s)
        for _ in range(cap):
            sc = []
            for i, (k, m) in enumerate(s):
                x = post((k, m)) * ((1 - q) ** b[i] if rule == "D" and not any_ok else 1.0)
                sc.append((x * q).sum() / x.sum() if m + b[i] < per else -1)
            b[int(np.argmax(np.round(sc, 12)))] += 1
        return tuple(b)

    def value(s, t):
        if t == rounds:
            return 0.0
        if goal == "any" and any(k for k, _ in s):
            return 1.0
        key = (s if rule != "optimal" else tuple(sorted(s)), t)
        if key in memo:
            return memo[key]
        s = key[0]
        best = -1.0
        for b in (batches(s) if rule == "optimal" else [greedy(s)]):
            outs = [(1.0, 0, ())]
            for (k, m), g in zip(s, b):
                x = post((k, m))
                pl = [(x * comb(g, l) * q ** l * (1 - q) ** (g - l)).sum() for l in range(g + 1)]
                outs = [(a * pl[l], c + l, ns + ((k + l, m + g),)) for a, c, ns in outs for l in range(g + 1)]
            if goal == "count":
                v = sum(a * (c + value(ns, t + 1)) for a, c, ns in outs)
            else:
                v = sum(a * (1.0 if c else value(ns, t + 1)) for a, c, ns in outs)
            best = max(best, v)
        memo[key] = best
        return best

    return value(tuple((0, 0) for _ in range(mechs)), 0)
