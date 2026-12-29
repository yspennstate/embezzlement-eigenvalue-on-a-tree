# Figures and numbers for the trees and for the walk (numpy). usage: walk_figs.py [names]
import math, os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from figs import Plot, lowest


def form(W, mu):                                             # matrix of Q_W, words sorted by length, root first
    W = sorted(W, key=lambda w: (len(w), w)); ix = {w: a for a, w in enumerate(W)}; B = np.zeros((len(W),) * 2); B[0, 0] = math.sqrt(mu[0])
    for w in W[1:]: a, b = ix[w], ix[w[:-1]]; B[a, b] = B[b, a] = math.sqrt(mu[w[-1]]) / 2
    return W, B


def sets(n, k):                                              # all admissible sets with 1, ..., n words; a letter is used only if the smaller ones are
    level = {frozenset([()])}; out = [level]
    for _ in range(n - 1):
        new = set()
        for W in level:
            for w in W:
                j = 1 if w == () else 0
                while j < k and w + (j,) in W: j += 1
                if j < k: new.add(W | {w + (j,)})
        level = new; out.append(level)
    return out


def best(level, mu):
    F = [form(W, mu) for W in level]; e = np.linalg.eigvalsh(np.array([B for _, B in F]))[:, -1]; i = int(np.argmax(e)); W, B = F[i]
    return float(e[i]), W, np.abs(np.linalg.eigh(B)[1][:, -1]), len(F)


def tree():
    mu, n = [0.5, 0.3, 0.2], 8; e, W, a, m = best(sets(n, 3)[-1], mu); kids = {w: [v for v in W if v and v[:-1] == w] for w in W}; pos = {}; leaf = [0]
    def place(w):
        for v in kids[w]: place(v)
        if kids[w]: x = (pos[kids[w][0]][0] + pos[kids[w][-1]][0]) / 2
        else: x = leaf[0]; leaf[0] += 1.9
        pos[w] = (x, -1.35 * len(w))
    place(()); o = ["\\begin{tikzpicture}[font=\\small]"]
    for w in W:
        if w:
            p, q = pos[w[:-1]], pos[w]; s = "above left" if q[0] < p[0] else "above right" if q[0] > p[0] else "right"
            o.append("\\draw (%.3f,%.3f) -- node[%s,inner sep=1.5pt] {%d} (%.3f,%.3f);" % (*p, s, w[-1] + 1, *q))
    x, y = pos[()]; o.append("\\draw (%.3f,%.3f) .. controls +(-0.9,1.3) and +(0.9,1.3) .. (%.3f,%.3f); \\node at (%.3f,%.3f) {1};" % (x, y, x, y, x, y + 1.18))
    for w, b in zip(W, a): o.append("\\filldraw[fill=gray!40] (%.3f,%.3f) circle (%.3f);" % (*pos[w], 0.62 * b))
    open("figs/tree.tex", "w", newline="").write("\n".join(o + ["\\end{tikzpicture}"]) + "\n")
    print("tree: mu %s n %d, best of %d: F* %.6f, words %s, weights %s" % (mu, n, m, e, ["".join(str(j + 1) for j in w) for w in W], np.round(a ** 2, 4).tolist()))


def small():
    N = 11; S = sets(N, 2); P = Plot(1.5, 11.5, -2.2, -0.6)
    for x, m in ((0.5, "o"), (0.7, "s"), (0.9, "t")):
        d = [1 - best(S[n - 1], [x, 1 - x])[0] for n in range(2, N + 1)]; P.marks([(n, math.log10(e)) for n, e in zip(range(2, N + 1), d)], m)
        print("small: mu1 %.1f, 1 - F* for n = 2..%d: %s" % (x, N, " ".join("%.5f" % e for e in d)), flush=True)
    P.ticks([(n, n) for n in range(2, 12)], [(math.log10(v), v) for v in (0.01, 0.02, 0.05, 0.1, 0.2)], "$n$", "$1-F^*(n)$"); P.save("small")


def lam(L, T, bits=46):                                      # Lam(L) for letters of size c = 1, 2, ... with weight T(c) - T(c+1)
    t = np.array([T(c) for c in range(1, L + 2)]); m = t[:-1] - t[1:]
    def positive(e):
        g = np.zeros(L + 1)
        for x in range(L, -1, -1):
            r = 2 - 2 * e - float(m[:L - x] @ g[x + 1:])
            if r <= 0: return False
            g[x] = 1 / r
        return True
    lo, hi = 0.0, 1.0
    for _ in range(bits):
        e = (lo + hi) / 2
        if positive(e): lo = e
        else: hi = e
    return lo


def ratio():
    P = Plot(1, 3.8, 0, 1.25); P.line([(1, 1), (3.8, 1)], "thin")
    for a, st in ((1.5, "thick,dotted"), (2.0, "thick,dashed"), (3.0, "thick")):
        S = sum(c ** -a for c in range(1, 200000)) + 200000 ** (1 - a) / (a - 1); pts = []
        for i in range(0, 14):
            L = int(round(10 * 2 ** (i * 0.7))); l, E = lam(L, lambda c: c ** -a), lowest(lambda u: math.ceil(u) ** -a, S, L); pts.append((math.log10(L), 2 * l / E))
        P.line(pts, st); print("ratio a = %.1f, S = %.4f: 2 Lam / E at L = %s" % (a, S, " ".join("%.0f: %.4f" % (10 ** x, y) for x, y in pts)), flush=True)
    P.ticks([(1, 10), (2, 100), (3, 1000)], [(y, y) for y in (0, 0.25, 0.5, 0.75, 1)], "$L$", "$2\\Lambda(L)/E(L)$"); P.save("ratio")


def ek(k, w):                                                # 2 e = w t_(k-1) + (1 - sqrt(1-w))^2, t_0 = 1, t_i^2/(1-t_i) + w t_i = w t_(i-1) - 2 e
    lo, hi = 0.0, w
    for _ in range(200):
        e = (lo + hi) / 2; t = 1.0
        for _ in range(k - 1):
            D = w * t - 2 * e
            if D <= 0: t = -1.0; break
            t = 2 * D / (w + D + math.sqrt((w + D) ** 2 + 4 * (1 - w) * D))
        if t > 0 and 2 * e <= w * t + (w / (1 + math.sqrt(1 - w))) ** 2: lo = e
        else: hi = e
    return lo


def jumps():
    P = Plot(-8, -0.3, 0, 1.25); P.line([(-8, 1), (-0.3, 1)], "thin")
    for k, st in ((1, "thin,dashed"), (2, "thick"), (3, "thick,dashed"), (4, "thick,dotted")):
        f = lambda x: ek(k, 10 ** x) / (0.5 * (10 ** x) ** (2 - 2.0 ** (1 - k))); P.line([(x, f(x)) for x in (-8 + i * 7.7 / 77 for i in range(78))], st)
        print("jumps k = %d: ratio at w = 1e-8, 1e-6, 1e-4, 1e-2, 0.5: %s" % (k, " ".join("%.4f" % f(x) for x in (-8, -6, -4, -2, math.log10(0.5)))))
    P.ticks([(x, "$10^{%d}$" % x) for x in (-8, -6, -4, -2)], [(y, y) for y in (0, 0.25, 0.5, 0.75, 1)], "$\\omega$", "$2e_k(\\omega)\\,\\omega^{-(2-2^{1-k})}$"); P.save("jumps")


def height():
    f = lambda x: 4.6 * math.exp(-((x - 3.6) / 1.3) ** 2) + 1.5 * math.exp(-((x - 7.7) / 0.7) ** 2) + 0.2 * math.exp(-((x - 5.6) / 2.6) ** 2)
    X = [i * 0.05 for i in range(191)]; M = [0.32, 0.8, 2.0, 5.0]; o = ["\\begin{tikzpicture}[font=\\small]"]; up = [x for x in X if f(x) > M[1]]; parts = []
    for x in up:
        if parts and x - parts[-1][-1] < 0.06: parts[-1].append(x)
        else: parts.append([x])
    for q in parts: o.append("\\fill[gray!%d] (%.2f,%.2f) -- %s -- (%.2f,%.2f) -- cycle;" % (35 if q is parts[0] else 15, q[0], M[1], " -- ".join("(%.2f,%.3f)" % (x, min(f(x), M[2])) for x in q), q[-1], M[1]))
    for i, m in enumerate(M): o.append("\\draw[dashed] (0,%.2f) -- (9.5,%.2f) node[right] {$M_{%d}$};" % (m, m, i))
    o.append("\\draw[thick] " + " -- ".join("(%.2f,%.3f)" % (x, f(x)) for x in X) + ";"); o.append("\\draw (0,0) -- (9.5,0) node[right] {words}; \\draw (0,0) -- (0,5.6) node[above] {$h$};")
    for q, t in zip(parts, ("B", "B'")): o.append("\\draw (%.2f,0.08) -- (%.2f,-0.08); \\node[below] at (%.2f,-0.1) {$%s$};" % (q[0], q[0], q[0], "b" if t == "B" else "b'")); o.append("\\node at (%.2f,1.05) {$%s$};" % ((q[0] + q[-1]) / 2, t))
    open("figs/height.tex", "w", newline="").write("\n".join(o + ["\\end{tikzpicture}"]) + "\n"); print("height: %d pieces above M_1" % len(parts))


if __name__ == "__main__":
    for f in sys.argv[1:] or "tree small jumps height ratio".split(): globals()[f]()
