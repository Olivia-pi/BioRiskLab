"""Second implementation of the headline numbers: plain Python, standard library only, imports nothing
from core.py, own random numbers, one world at a time, posterior recomputed from scratch each time.
python verify_independent.py   (about 1-2 minutes)"""
import json, math, os, random
from statistics import NormalDist

ND = NormalDist(); Phi = lambda x: 0.5 * math.erfc(-x / math.sqrt(2)); random.seed(987654321)
HERE = os.path.dirname(os.path.abspath(__file__))
REF = json.load(open(os.path.join(HERE, "results", "results.json")))
ok_all = True


def check(name, mine, ref, tol):
    global ok_all
    good = abs(mine - ref) <= tol; ok_all &= good
    print(f"{'一致' if good else '不一致'}  {name}: 独立 {mine:.4f}  主程序 {ref:.4f}  容差 {tol:.4f}")


def simpson(f, lo, hi, n):
    h = (hi - lo) / n
    return h / 3 * sum((1 if i in (0, n) else 4 if i % 2 else 2) * f(lo + i * h) for i in range(n + 1))


# --- 1. DORADO through ratios of exchangeable-sequence probabilities a(k,m) ---
def dorado2(rho, G, n=10, p=.1):
    c, s, d = ND.inv_cdf(p), math.sqrt(rho), math.sqrt(1 - rho)
    a = {(k, m): simpson(lambda z: ND.pdf(z) * Phi((c + s * z) / d) ** k * Phi(-(c + s * z) / d) ** (m - k), -8, 8, 1600)
         for m in range(n + 1) for k in range(m + 1)}
    V = {}
    for m in range(n, -1, -1):
        for k in range(m + 1):
            best = 0.0
            for g in range(1, min(G, n - m) + 1):
                v = g * (a[k + 1, m + 1] / a[k, m] * 2000 / 1.1 ** 5 - 100)
                v += sum(math.comb(g, l) * a[k + l, m + g] / a[k, m] * V[k + l, m + g] for l in range(g + 1)) / 1.01 ** 5
                best = max(best, v)
            V[k, m] = best
    return V[0, 0]


for rho, G in ((.3, 1), (.3, 3), (.7, 3), (.9, 10)):
    ref = next(r for r in REF["a"]["a6_dorado"] if r["kind"] == "D" and r["rho"] == rho and r["G"] == G)
    check(f"DORADO rho={rho} G={G} 净现值（论文 {ref['paper_npv']}）", dorado2(rho, G), ref["npv"], 0.3)

# --- 2. strategies, event by event ---
RHO, NODES = .4, [(-4 + .32 * i, math.exp(-(-4 + .32 * i) ** 2 / 2)) for i in range(26)]
SR, SE = math.sqrt(RHO), math.sqrt(1 - RHO)


def world():
    out = []
    for g in range(6):
        shift, M = random.gauss(0, .06), random.gauss(0, 1)
        for _ in range(4):
            p = min(.60, max(.08, .289 + shift + random.gauss(0, .04))); c = ND.inv_cdf(p)
            out.append(dict(g=g, p=p, win=c + SR * M + SE * random.gauss(0, 1) > 0, stall=random.random() < .2,
                            q=[Phi((c + SR * z) / SE) for z, _ in NODES]))
    return out


def post_mean(proj, wins, losses):
    num = den = 0.0
    for i, (_, w) in enumerate(NODES):
        for x in wins: w *= x["q"][i]
        for x in losses: w *= 1 - x["q"][i]
        num += w * proj["q"][i]; den += w
    return num / den


def play(ws, rule):
    money, wins, losses, waiting, touched = 8.0, [], [], [], []
    for _ in range(4):
        finishing = []
        for x in waiting:
            if money >= .5: money -= .5; finishing.append(x)
        fresh = []; already_won = bool(wins)
        for _ in range(3):
            left = [x for x in ws if not any(x is y for y in touched)]
            if not left or money < 1: break
            def score(x):
                same = lambda L: [y for y in L if y["g"] == x["g"]]
                if rule == "B": return x["p"]
                if rule == "R": return x["p"] - 10 * sum(y["p"] > x["p"] for y in same(ws))
                if rule == "C": return post_mean(x, [], same(touched))
                pretend = same(fresh + finishing) if rule == "D" and not already_won else []
                return post_mean(x, same(wins), same(losses) + pretend)
            best = max(left, key=score); touched.append(best); fresh.append(best); money -= 1
        waiting = [x for x in fresh if x["stall"]]
        for x in finishing + [x for x in fresh if not x["stall"]]:
            (wins if x["win"] else losses).append(x)
    return len(wins)


N, acc = 5000, {k: [] for k in "BRCLD"}
for _ in range(N):
    ws = world()
    for k in acc: acc[k].append(play(ws, k))
for k, v in acc.items():
    ref = REF["c"]["main"][k]; pa = sum(x > 0 for x in v) / N; m = sum(v) / N; sd = math.sqrt(sum((x - m) ** 2 for x in v) / N)
    f = 3 * math.sqrt(1 / N + 1 / 20000)
    check(f"策略 {k} P(至少1个)", pa, ref["P_any"], f * math.sqrt(pa * (1 - pa))); check(f"策略 {k} 期望推进数", m, ref["E_n"], f * sd)
for o in "BRL":
    for lab, fn, key in (("P(至少1个)差", lambda x: float(x > 0), "P_any"), ("期望推进数差", float, "E_n")):
        d = [fn(a) - fn(b) for a, b in zip(acc["D"], acc[o])]; m = sum(d) / N; sd = math.sqrt(sum((x - m) ** 2 for x in d) / N)
        check(f"D-{o} {lab}", m, REF["c"]["D_vs"][o][key][0], 3 * sd * math.sqrt(1 / N + 1 / 20000))
same = all((a > 0) == (b > 0) for a, b in zip(acc["C"], acc["D"]))
print("C 与 D 在每个世界里『有没有至少一个成功』完全相同：", same); ok_all &= same
print("全部一致" if ok_all else "存在不一致")
