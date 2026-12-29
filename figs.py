# Data and TikZ code for the figures (standard library only). usage: figs.py [names]
import math, os, random, sys

os.makedirs("figs", exist_ok=True)


class Plot:
    def __init__(s, x0, x1, y0, y1, w=9.0, h=5.0):
        s.b = (x0, x1, y0, y1, w, h); s.o = ["\\begin{tikzpicture}[font=\\small]"]

    def xy(s, x, y):
        x0, x1, y0, y1, w, h = s.b
        return "(%.3f,%.3f)" % ((x - x0) / (x1 - x0) * w, (y - y0) / (y1 - y0) * h)

    def ticks(s, xs, ys, xl, yl):
        w, h = s.b[4:]
        for x, t in xs: s.o.append("\\draw %s -- +(0,0.1); \\node[below] at %s {%s};" % (s.xy(x, s.b[2]), s.xy(x, s.b[2]), t))
        for y, t in ys: s.o.append("\\draw %s -- +(0.1,0); \\node[left] at %s {%s};" % (s.xy(s.b[0], y), s.xy(s.b[0], y), t))
        s.o.append("\\node[below] at (%.2f,-0.5) {%s};" % (w / 2, xl)); s.o.append("\\node[rotate=90] at (-1.25,%.2f) {%s};" % (h / 2, yl))

    def line(s, pts, st="thick"): s.o.append("\\draw[%s] %s;" % (st, " -- ".join(s.xy(*p) for p in pts)))

    def marks(s, pts, m):
        for p in pts:
            s.o.append({"o": "\\draw[fill=white] %s circle (0.08);", "s": "\\fill %s ++(-0.07,-0.07) rectangle +(0.14,0.14);", "t": "\\fill %s ++(0,0.1) -- +(-0.1,-0.18) -- +(0.1,-0.18) -- cycle;"}[m] % s.xy(*p))

    def save(s, name):
        s.o.insert(1 + s.o[1:].count("BACK"), "\\draw (0,0) rectangle (%.2f,%.2f);" % s.b[4:])
        open("figs/" + name + ".tex", "w", newline="").write("\n".join(s.o + ["\\end{tikzpicture}"]) + "\n")


def bessel(nu, x):
    t = (x / 2) ** nu / math.gamma(nu + 1); s = t
    for k in range(1, 80):
        t *= -(x / 2) ** 2 / (k * (k + nu)); s += t
    return s


def zero(nu):
    b = 2.0 + nu
    while bessel(nu, b) > 0: b += 0.02
    a = b - 0.02
    for _ in range(60):
        m = (a + b) / 2
        if bessel(nu, m) > 0: a = m
        else: b = m
    return a


def const():
    P = Plot(0, 10, 0, 50)
    P.line([(0, math.pi ** 2), (10, math.pi ** 2)], "dashed")
    P.line([(k / 10, zero(math.sqrt(0.25 + k / 10)) ** 2) for k in range(101)])
    P.ticks([(x, x) for x in (0, 2, 4, 6, 8, 10)], [(y, y) for y in (0, 10, 20, 30, 40, 50)], "$\\kappa/S^2$", "$j_\\nu^2$"); P.save("const")
    for k in (0, 1, 2, 5, 10): print("const kappa/S^2 = %g: j_nu^2 = %.4f" % (k, zero(math.sqrt(0.25 + k)) ** 2))


def ground():
    P = Plot(0, 1, 0, 3.2)
    for k, st in ((0, "thick"), (2, "thick,dashed"), (12, "thick,dotted")):
        nu = math.sqrt(0.25 + k); j = zero(nu); N = 400
        v = [(1 - i / N) * bessel(nu, j * (1 - i / N)) ** 2 for i in range(N)] + [0.0]; Z = sum(v) / N
        P.line([(i / N, v[i] / Z) for i in range(0, N + 1, 4)], st)
        print("ground kappa/S^2 = %g: nu %.3f, max %.3f at x = %.3f, mean x %.3f" % (k, nu, max(v) / Z, v.index(max(v)) / N, sum(i / N * x for i, x in enumerate(v)) / N / Z))
    P.ticks([(x / 4, "%g" % (x / 4)) for x in range(5)], [(y, y) for y in (0, 1, 2, 3)], "$x$", "$g(x)^2$"); P.save("ground")


def walk():
    random.seed(3); L, K, S = 120, 58, math.pi ** 2 / 6; d = 0.1; got = {}; count = [0, 0, 0]; n = 20000
    for _ in range(n):
        c = [int((1 - random.random()) ** -0.5) for _ in range(K)]
        big = [i for i, x in enumerate(c) if x > 0.1 * L]
        path = [0]
        for x in c: path.append(path[-1] + x)
        if not big: kind = 0
        elif len(big) == 1:
            i = big[0]; pos = S * (i + 1) + c[i]
            kind = 1 if pos <= (1 - d) * L else 2
        else: continue
        count[kind] += 1
        if kind == 0 and abs(path[-1] - S * K) < 6 and max(c) < 8: got.setdefault(0, path)
        if kind == 1 and 14 < big[0] < 22 and 34 < c[big[0]] < 45: got.setdefault(1, path)
        if kind == 2 and 30 < big[0] < 40 and 70 < c[big[0]] < 85: got.setdefault(2, path)
    P = Plot(0, K, 0, 140)
    P.o.append("BACK"); P.o[-1] = "\\fill[gray!25] %s rectangle %s;" % (P.xy(0, (1 - d) * L), P.xy(K, L))
    P.line([(0, 0), (K, S * K)], "dashed"); P.line([(0, L), (K, L)], "thin")
    for k, st in ((0, "thick"), (1, "thick"), (2, "thick")):
        pts = [(0, 0)]
        for i, v in enumerate(got[k][1:], 1):
            if v > 140: pts += [(i, pts[-1][1]), (i, 140)]; break
            pts += [(i, pts[-1][1]), (i, v)]
        P.line(pts, st)
    P.ticks([(x, x) for x in range(0, 60, 10)], [(0, 0), (40, 40), (80, 80), (120, "$L$")], "$l$", "$C(j_1\\cdots j_l)$"); P.save("walk")
    print("walk: of", n, "paths, no large letter %d, one below the zone %d, one into the zone or above %d" % tuple(count))


def lowest(T, S, L):
    """lowest eigenvalue of -S^2 u'' + T u on (0,L), zero boundary values; T constant on each of many short cells"""
    c = [0.0, 0.01]
    while c[-1] * 1.004 < L: c.append(c[-1] * 1.004)
    c[-1] = L; V = [T((a + b) / 2) for a, b in zip(c, c[1:])]; H = [b - a for a, b in zip(c, c[1:])]
    def positive(E):
        u, v = 0.0, 1.0
        for h, W in zip(H, V):
            k2 = (E - W) / S ** 2; k = math.sqrt(abs(k2)); x = k * h
            if x < 1e-9: u, v = u + h * v, v
            elif k2 > 0: u, v = u * math.cos(x) + v * math.sin(x) / k, v * math.cos(x) - u * k * math.sin(x)
            else: u, v = u * math.cosh(x) + v * math.sinh(x) / k, v * math.cosh(x) + u * k * math.sinh(x)
            if u <= 0: return False
            m = max(abs(u), abs(v)); u /= m; v /= m
        return True
    lo, hi = 0.0, 1 + (math.pi * S / L) ** 2
    for _ in range(50):
        m = (lo + hi) / 2
        if positive(m): lo = m
        else: hi = m
    return lo


def energy():
    print("energy: check T = 0, S = 1, L = 7: L^2 E = %.5f" % (49 * lowest(lambda t: 0.0, 1.0, 7.0)))
    P = Plot(1, 5, -7, 0); xs = [1 + i / 8 for i in range(33)]
    print("energy: limits 2 L^2 (E/2) / S^2: pi^2 = %.4f, tail t^-2 (S = 2, kappa = 1): %.4f" % (math.pi ** 2, zero(math.sqrt(0.5)) ** 2))
    pw = lambda a: (lambda t: min(1.0, t ** -a))
    for name, T, S, st in (("exp", lambda t: math.exp(-t), 1, "thick"), ("t^-3", pw(3), 1.5, "thick,dashed"), ("t^-2", pw(2), 2, "thick,dash dot"), ("t^-1.5", pw(1.5), 3, "thick,dotted")):
        E = [lowest(T, S, 10 ** x) for x in xs]
        pts = [(x, math.log10(e / 2)) for x, e in zip(xs, E)]; P.line([p for p in pts if p[1] >= -7], st)
        print("energy", name, " ".join("L=1e%g: L^2E/S^2 %.3f E/T %.3f" % (x, 100 ** x * e / S ** 2, e / T(10 ** x) if T(10 ** x) else float("inf")) for x, e in zip(xs, E) if x == int(x)), flush=True)
    P.line([(1, math.log10(0.5) - 1.5), (5, math.log10(0.5) - 7.5 + 0.0)] if math.log10(0.5) - 7.5 >= -7 else [(1, math.log10(0.5) - 1.5), ((7 + math.log10(0.5)) / 1.5, -7)], "thin")
    lo, hi = 10.0, 1e6
    while hi / lo > 1.001:
        m = math.sqrt(lo * hi); lo, hi = (m, hi) if math.pi ** 2 * 9 / m ** 2 > m ** -1.5 else (lo, m)
    print("energy: tail t^-1.5: pi^2 S^2/L^2 = T(L) at L = %.0f" % lo)
    P.ticks([(x, "$10^{%d}$" % x) for x in range(1, 6)], [(y, "$10^{%d}$" % y if y else "1") for y in range(-6, 1, 2)], "$\\ln n$", "$\\frac12E(\\ln n)$"); P.save("energy")


def squeezed():
    ent = lambda N: (N + 1) * math.log(N + 1) - N * math.log(N)
    P = Plot(-2, 1, -0.25, 3)
    for e, st in ((0.1, "thick,dotted"), (0.01, "thick"), (0.001, "thick,dashed")):
        f = math.pi / math.sqrt(2 * e) / math.log(2)
        pts = [(-2 + 3 * i / 60, math.log10(f * ent(10 ** (-2 + 3 * i / 60)))) for i in range(61)]
        P.line([(x, y) for x, y in pts if -0.25 <= y <= 3], st)
        print("squeezed error %g: N=1 needs %.1f ebits, target entropy %.3f bits, ratio %.2f" % (e, f * ent(1), ent(1) / math.log(2), f * math.log(2)))
    P.ticks([(-2, "0.01"), (-1, "0.1"), (0, 1), (1, 10)], [(0, 1), (1, 10), (2, 100), (3, 1000)], "mean number of photons per mode", "shared ebits"); P.save("squeezed")


def num():
    rows = {}
    for z in open("bessel_check_continuous.log"):
        w = z.split()
        if w and w[0] == "kappa": step = w[-1]
        elif w and step == "0.05": rows.setdefault(w[2], []).append((math.log(float(w[1])), float(w[w.index("=") + 1])))
    k = 1 / (math.pi ** 2 / 6) ** 2; j2 = zero(math.sqrt(0.25 + k)) ** 2
    si = sum((-1) ** i * (2 * math.pi) ** (2 * i + 1) / ((2 * i + 1) * math.factorial(2 * i + 1)) for i in range(40))
    lim = math.pi ** 2 + k * 2 * math.pi * si; m = 1.0742582; h = 1e-4
    slope = (zero(m + h) ** 2 - zero(m - h) ** 2) / (2 * h) / (2 * m)
    print("num: j_nu^2 %.4f, limit of the sine %.4f, limit of order %.3f: %.4f" % (j2, lim, m, zero(m) ** 2 + (k - m * m + 0.25) * slope))
    P = Plot(math.log(25), math.log(4000), 0, 15); a, b = math.log(25), math.log(4000)
    P.line([(a, j2), (b, j2)], "dashed"); P.line([(a, lim), (b, lim)], "dashed"); P.line([(a, math.pi ** 2), (b, math.pi ** 2)], "dotted")
    P.marks(rows["sine"], "s"); P.marks(rows["nu"], "o")
    P.ticks([(math.log(x), x) for x in (40, 160, 640, 2560)], [(y, y) for y in (0, 5, 10, 15)], "$\\ln n$", "$2\\ln^2n\\,(1-F)/S^2$"); P.save("num")
    print("num", rows)


def tails():
    P = Plot(0, 20, -8, 0)
    def steps(sizes, weights, st, name):
        # T(u) = weight of the sizes >= u, a decreasing step function
        rest = math.fsum(weights); pts = [(0, 0.0)]; second = math.fsum(c * c * w for c, w in zip(sizes, weights))
        for c, w in zip(sizes, weights):
            if c > 20 or rest <= 1e-8: break
            pts.append((c, math.log10(rest))); rest -= w
            if rest <= 1e-8: break
            pts.append((c, math.log10(rest)))
        P.line(pts, st); print("tails", name, "S %.4f, mean of c^2 %.4f" % (math.fsum(c * w for c, w in zip(sizes, weights)), second))
    steps([j * math.log(2) for j in range(1, 60)], [2.0 ** -j for j in range(1, 60)], "thick", "squeezed, one photon per mode")
    M = 120; deg = [1] + [0] * M
    for part in range(1, M + 1, 2):
        for e in range(M, part - 1, -1): deg[e] += deg[e - part]
    Z = math.fsum(g * math.exp(-e) for e, g in enumerate(deg))
    lev = [(e + math.log(Z), g * math.exp(-e) / Z) for e, g in enumerate(deg) if g]
    steps([c for c, _ in lev], [w for _, w in lev], "thick,dashed", "half Ising chain, levels 1, 3, 5, ...")
    P.line([(u / 10, -2 * math.log10(max(1, u / 10))) for u in range(0, 201)], "thick,dotted")
    P.ticks([(x, x) for x in (0, 5, 10, 15, 20)], [(y, "$10^{%d}$" % y if y else "1") for y in (-8, -6, -4, -2, 0)], "$u$", "$T(u)$"); P.save("tails")


def exponent():
    P = Plot(0, 4, 0, 2.5)
    P.o.append("\\fill[gray!25] %s rectangle %s;" % (P.xy(0, 0), P.xy(1, 2.5)))
    P.line([(0, 0), (2, 2), (4, 2)]); P.line([(2, 0), (2, 2)], "dashed")
    for x, y, t in ((0.5, 2.2, "$S=\\infty$"), (1.5, 0.45, "case (c)"), (3, 0.45, "case (a)"), (2, 2.22, "case (b)")): P.o.append("\\node at %s {%s};" % (P.xy(x, y), t))
    P.ticks([(x, x) for x in range(5)], [(0, 0), (1, 1), (2, 2)], "$a$", "exponent"); P.save("exponent")


def potential():
    P = Plot(0, 1, 0, 60); k = 2.0; nu = math.sqrt(0.25 + k); j = zero(nu); lev = j * j; N = 200
    v = [(1 - i / N) * bessel(nu, j * (1 - i / N)) ** 2 for i in range(N)] + [0.0]; Z = sum(v) / N
    P.line([(i / 400, k / (1 - i / 400) ** 2) for i in range(400) if k / (1 - i / 400) ** 2 <= 60])
    P.line([(0, lev), (1, lev)], "dashed"); P.line([(i / N, lev + 10 * v[i] / Z) for i in range(N + 1)], "thick,dotted")
    x = 1 - math.sqrt(k / lev); print("potential: kappa/S^2 = 2, level %.3f, potential reaches the level at x = %.3f, weight beyond it %.4f" % (lev, x, sum(v[i] for i in range(N + 1) if i / N > x) / N / Z))
    P.ticks([(x / 4, "%g" % (x / 4)) for x in range(5)], [(y, y) for y in (0, 20, 40, 60)], "$x$", "energy"); P.save("potential")


def light():
    a, b = [], []
    for z in open("squeezed_check.log"):
        w = z.split(); e = int(w[1] if w[0] == "ebits" else w[2])
        if w[0] == "ebits": a.append((math.log2(e), float(w[5])))
        elif w[0] == "improve:" and e > 16: a.append((math.log2(e), float(w[8])))
        elif w[0] == "blocks:" and e <= 320: b.append((math.log2(e), float(w[w.index("a") - 1])))
    P = Plot(-0.3, 8.8, 0, 11); P.line([(-0.3, math.pi ** 2), (8.8, math.pi ** 2)], "dashed"); P.marks(b, "s"); P.marks(a, "o"); print("light", a[-2:], b)
    P.ticks([(x, 2 ** x) for x in range(0, 9)], [(y, y) for y in (0, 2, 4, 6, 8, 10)], "shared ebits", "$2\\ln^2n\\,(1-F)/S^2$"); P.save("light")


def level(L, q):                                             # lowest eigenvalue of -d^2/dt^2 + q 4^(-2j) on (4^(j-1), 4^j], interval (0, L)
    def positive(lam):
        a, f, g = 4.0 ** -9, 0.0, 1.0
        for j in range(-8, 6):
            b = min(4.0 ** j, L); w = q * 16.0 ** -j - lam; r = math.sqrt(abs(w)); d = b - a
            if w > 0: C, S = math.cosh(r * d), math.sinh(r * d) / r
            else:
                C, S = math.cos(r * d), math.sin(r * d) / r
                if r and math.atan2(f * r, g) + r * d >= math.pi: return False
            f, g = f * C + g * S, f * w * S + g * C; a = b
            if f <= 0: return False
            if b >= L: return True
    lo, hi = 0.0, 100 / L ** 2 + q
    for _ in range(60):
        m = (lo + hi) / 2
        if positive(m): lo = m
        else: hi = m
    return lo


def steps():
    P = Plot(0, 2, 0, 40); P.line([(0, math.pi ** 2), (2, math.pi ** 2)], "thin")
    for q, st in ((1, "thick"), (4, "thick,dashed"), (16, "thick,dotted")):
        D = [(x / 60, 16 ** (x / 60) * level(4 ** (x / 60), q)) for x in range(121)]; P.line(D, st)
        print("steps q = 1/S^2 = %d: smallest %.3f largest %.3f, at x = 0, 1, 2: %.3f %.3f %.3f" % (q, min(d[1] for d in D), max(d[1] for d in D), D[0][1], D[60][1], D[120][1]))
    P.ticks([(x, x) for x in (0, 0.5, 1, 1.5, 2)], [(y, y) for y in (0, 10, 20, 30, 40)], "$x$", "$L^2E(L)/S^2$"); P.save("steps")


def scaling():                                               # error of explicit states for one large letter and M equal small ones, from jumps_check.log
    D = {}
    for z in open("jumps_check.log"):
        f = z.split(); D.setdefault((float(f[2]), int(f[4])), []).append((math.log10(float(f[6])), math.log10(float(f[-1]))))
    P = Plot(-5.3, -1.7, -0.55, 1.6); P.line([(-5.3, math.log10(0.5)), (-1.7, math.log10(0.5))], "thin")
    for (lm, k), pts in sorted(D.items()):
        if k == 1 and lm != 20000: continue
        if k > 1 and lm not in (200, 20000): continue
        P.line(pts, "thick" if lm == 20000 else "thick,dashed"); P.marks(pts, {1: "o", 2: "s", 3: "t"}[k])
        print("scaling ln M %g k %d" % (lm, k), ["%.4f" % 10 ** y for x, y in pts])
    P.ticks([(x, "$10^{%d}$" % x) for x in range(-5, -1)], [(math.log10(v), v) for v in (0.5, 1, 2, 5, 10, 20)], "$\\omega$", "error$/\\omega^{2-2^{1-k}}$"); P.save("scaling")


def count():                                                 # |W_L| against the bound (eq:count), from more_checks.json
    import json
    D = json.load(open("more_checks.json", encoding="utf-8"))["count"]
    P = Plot(0, 8, 0, 0.45)
    for r, st in zip(D["ratio"], ("thick", "thick,dashed", "thick,dotted", "thick,dash dot", "thin,dashed")): P.line(list(zip(D["L"], r)), st)
    print("count: largest ratio %.4f" % max(max(r) for r in D["ratio"]))
    P.ticks([(x, x) for x in (0, 2, 4, 6, 8)], [(y, y) for y in (0, 0.1, 0.2, 0.3, 0.4)], "$L$", "words\\,/\\,bound"); P.save("count")


def treecheck():                                             # tree_check.log: the exact test of Theorem thm:exact for n <= 7
    import re
    D = {}
    for z in open("tree_check.log"):
        m = re.match(r"exact mu (\[.*?\]) n (\d+) iteration (\S+) best of (\d+) trees (\S+) difference (\S+)", z)
        if m: D.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(4)), float(m.group(6))))
    st = ("thick", "thick,dashed", "thick,dotted", "thick,dash dot", "thin,dashed")
    P = Plot(1.5, 7.5, 0, 3.2, w=6.0, h=3.6)
    cnt = {}                                                 # the number of admissible sets depends only on the number of letters
    for mu, r in D.items():
        k = len(mu.split(","))
        assert cnt.setdefault(k, [(n, c) for n, c, d in r]) == [(n, c) for n, c, d in r]
    for k, s in zip(sorted(cnt), ("thick", "thick,dash dot")):
        pts = [(n, math.log10(c)) for n, c in cnt[k]]; P.line(pts, s); P.marks(pts, "o")
    P.ticks([(x, x) for x in range(2, 8)], [(math.log10(v), v) for v in (1, 10, 100, 1000)], "$n$", "admissible sets"); P.save("treecount")
    P = Plot(1.5, 7.5, -3, 3, w=6.0, h=3.6)
    P.line([(1.5, 0), (7.5, 0)], "thin")
    for (mu, r), s in zip(D.items(), st):
        pts = [(n, d / 1e-15) for n, c, d in r]; P.line(pts, s); P.marks(pts, "o")
    P.ticks([(x, x) for x in range(2, 8)], [(y, y) for y in (-2, 0, 2)], "$n$", "difference$/10^{-15}$"); P.save("treediff")
    print("treecheck: %d targets, largest |difference| %.2e, most trees %d" % (len(D), max(abs(d) for r in D.values() for n, c, d in r), max(c for r in D.values() for n, c, d in r)))


def spectrum():                                              # squared Schmidt coefficients of the best state, from more_checks.json
    import json
    D = json.load(open("more_checks.json", encoding="utf-8"))["state"]["n"]
    P = Plot(0, 1.7, -3.7, 0, w=7.0, h=4.5)
    for (n, r), s in zip(sorted(D.items(), key=lambda t: int(t[0])), ("thick,dotted", "thick,dashed", "thick")):
        P.line([(math.log10(i + 1), math.log10(p)) for i, p in enumerate(r["p"])], s)
    h = sum(1 / i for i in range(1, 41)); P.line([(math.log10(i), math.log10(1 / (i * h))) for i in (1, 40)], "thin")
    P.ticks([(math.log10(v), v) for v in (1, 2, 5, 10, 20, 40)], [(-k, "$10^{-%d}$" % k if k else "1") for k in range(0, 4)], "rank $i$", "$p_i$"); P.save("spectrum")
    print("spectrum: n = 40 largest %.4f smallest %.2e" % (D["40"]["p"][0], D["40"]["p"][-1]))


def nestgrid():                                              # best trees for mu = (0.6, 0.4), n = 2, ..., 40, from more_checks.json
    import json
    D = json.load(open("more_checks.json", encoding="utf-8"))["nested"]
    words = D["words"]; N = len(words); rows = {int(n): sorted(v) for n, v in D["rows"].items()}; nmax = max(rows)
    w, h = 9.0, 5.0; dx = w / N; dy = h / (nmax - 1)
    o = ["\\begin{tikzpicture}[font=\\small]", "\\draw (0,0) rectangle (%.2f,%.2f);" % (w, h)]
    bad = []
    for n in range(2, nmax + 1):
        idx = rows[n]; a = b = idx[0]
        for i in idx[1:] + [None]:
            if i is not None and i == b + 1: b = i; continue
            o.append("\\fill (%.3f,%.3f) rectangle (%.3f,%.3f);" % (a * dx, (n - 2) * dy, (b + 1) * dx, (n - 1) * dy))
            if i is not None: a = b = i
        if n > 2 and not set(rows[n - 1]) <= set(idx):
            bad.append(n); y = (n - 1.5) * dy; o.append("\\draw[->] (%.2f,%.3f) -- (%.2f,%.3f);" % (w + 0.5, y, w + 0.1, y))
    for ell in range(0, max(len(x) for x in words) + 1):
        first = [i for i, x in enumerate(words) if len(x) == ell]
        if ell != 1: o.append("\\draw (%.3f,0) -- +(0,-0.1); \\node[below] at (%.3f,-0.1) {%d};" % (first[0] * dx, first[0] * dx, ell))
    for n in (2, 10, 20, 30, 40): o.append("\\draw (0,%.3f) -- +(0.1,0); \\node[left] at (0,%.3f) {%d};" % ((n - 1.5) * dy, (n - 1.5) * dy, n))
    o.append("\\node[below] at (%.2f,-0.7) {words, by length $\\ell$; a tick marks the first word of length $\\ell$};" % (w / 2))
    o.append("\\node[rotate=90] at (-0.9,%.2f) {$n$};" % (h / 2))
    open("figs/nested.tex", "w", newline="").write("\n".join(o + ["\\end{tikzpicture}"]) + "\n"); print("nested: %d words, not nested at n =" % N, bad)


if __name__ == "__main__":
    for f in sys.argv[1:] or "const ground walk energy squeezed num tails exponent potential light steps scaling count nestgrid treecheck spectrum".split(): globals()[f]()
