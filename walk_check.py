# Random tests of the statements about Lam(L) and about the ground state (numpy). Every printed "worst" number has to be at most 1.
import math, os, sys, threading
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from walk_figs import best, ek, sets

R = np.random.default_rng(5)


def target(k):
    while True:
        mu = np.sort(R.dirichlet(np.full(k, 10 ** R.uniform(-0.5, 0.5))))[::-1]
        if mu[-1] > 0.03 and mu[0] < 0.8: return mu


sys.setrecursionlimit(20000)
threading.stack_size(128 * 1024 * 1024)


def root(L, mu, c, e):                                       # g_e(0) from the recursion, None if it is not positive
    box = {}
    def run():
        box["v"] = _root(L, mu, c, e)
    th = threading.Thread(target=run); th.start(); th.join()
    return box["v"]


def _root(L, mu, c, e):
    memo = {}
    def g(x, key):
        if len(memo) > 200000: raise RuntimeError("too many states")
        if key not in memo:
            r = 2 - 2 * e
            for j, (m, s) in enumerate(zip(mu, c)):
                if x + s <= L:
                    v = g(x + s, key[:j] + (key[j] + 1,) + key[j + 1:])
                    if v is None: memo[key] = None; return None
                    r -= m * v
            memo[key] = 1 / r if r > 0 else None
        return memo[key]
    return g(0.0, (0,) * len(mu))


def lam(L, mu, c):
    lo, hi = 0.0, 1.0
    for _ in range(48):
        e = (lo + hi) / 2
        if root(L, mu, c, e) is not None: lo = e
        else: hi = e
    return lo


def matrix(L, mu, c):                                        # lowest eigenvalue of the form on all words with C <= L
    W = [((), 0.0)]; ix = {(): 0}; E = []; i = 0
    while i < len(W):
        w, x = W[i]
        for j in range(len(mu)):
            if x + c[j] <= L: v = w + (j,); ix[v] = len(W); W.append((v, x + c[j])); E.append((i, ix[v], math.sqrt(mu[j]) / 2))
        i += 1
        if len(W) > 700: return None
    A = np.eye(len(W))
    for a, b, s in E: A[a, b] = A[b, a] = -s
    return float(np.linalg.eigvalsh(A)[0]), len(W)


def walk():
    d, w = 0.0, {k: 0.0 for k in ("root bound", "longer interval", "equal letters", "lost letter", "large letters", "lower bound for e_k", "best tree")}; m = 0
    trees = {2: sets(9, 2), 3: sets(7, 3)}
    for _ in range(60):
        k = int(R.integers(2, 4)); mu = target(k); c = -np.log(mu); L = float(R.uniform(0.3, 5)); l = lam(L, mu, c); x = matrix(L, mu, c)
        if x:
            d = max(d, abs(x[0] - l)); m += 1
            if x[1] < len(trees[k]): w["best tree"] = max(w["best tree"], (1 - best(trees[k][x[1]], mu)[0]) / l)  # n = |W_L| + 1
        if l <= 0.25:
            for eps in (0.9, 0.5, 0.2, 0.05): w["root bound"] = max(w["root bound"], (root(L, mu, c, (1 - eps) * l) - 1) / (8 * math.sqrt(l) / eps))
        for r in (0.3, 2.0): w["longer interval"] = max(w["longer interval"], (l - lam(L + r, mu, c)) / (17 * (1 + r / c[0]) * l ** 1.5))
        w["equal letters"] = max(w["equal letters"], (1 - math.cos(math.pi / (math.floor(L / c[0]) + 2))) / l)
        w["lost letter"] = max(w["lost letter"], mu[c > L].sum() / 2 / l)
        for u in c:
            q = math.floor(L / u) + 1; om = float(mu[c >= u].sum())
            if om < 1: v = ek(q, om); w["large letters"] = max(w["large letters"], v / l); w["lower bound for e_k"] = max(w["lower bound for e_k"], 0.5 * 3.0 ** (1 - q) * om ** (2 - 2.0 ** (1 - q)) / v)
    print("recursion against %d matrices: largest difference %.1e" % (m, d))
    for a, b in w.items(): print("worst %s: %.4f" % (a, b))


def example():                                               # one letter of weight 1 - w, M equal letters of total weight w and size u, L = (k - 1/2) u
    for k, om in ((2, 0.3), (2, 0.05), (3, 0.3)):
        mu, s = [1 - om, om], -math.log(1 - om)
        for u in (5.0, 20.0, 80.0): print("example k %d w %.2f u %.0f: Lam %.6f e_k %.6f" % (k, om, u, lam((k - 0.5) * u, mu, [s, u]), ek(k, om)))


def ground(V, S, h):
    N = len(V) - 1; A = np.diag(V[:N] + 2 * S * S / h / h) - np.diag(np.full(N - 1, S * S / h / h), 1) - np.diag(np.full(N - 1, S * S / h / h), -1)
    e, U = np.linalg.eigh(A); return e[0], np.abs(U[:, 0]) / math.sqrt(h)


def state():
    N = 160; w = [0.0] * 5
    for _ in range(100):
        S = 10 ** R.uniform(-1, 1); Y = 10 ** R.uniform(0, 2); h = Y / N; x = np.arange(1, N) * h
        cuts = np.sort(R.uniform(0, Y, R.integers(1, 6))); lev = np.sort(10 ** R.uniform(-3, 3, len(cuts))) * S * S / Y ** 2 * 10
        V = np.zeros(N)
        for a, b in zip(cuts, lev): V[x.searchsorted(a):] = b
        l, u = ground(V, S, h); m = u.max(); g = np.diff(np.concatenate([[0], u, [0]])) / h
        w[0] = max(w[0], np.max(np.abs(g)) * S / math.sqrt(l) / m); w[1] = max(w[1], m * m * S / math.sqrt(l)); w[2] = max(w[2], m * u.sum() * h / 2)
        for a in (0.02, 0.05, 0.1): w[3] = max(w[3], (1 - 6 * a) / (np.sum(np.maximum(u - a * m, 0) ** 2) * h))
        for eta in (0.03, 0.08, 0.15):
            r = int(eta * S / math.sqrt(l) / h)
            if r: w[4] = max(w[4], ground(V[r:], S, h)[0] * (1 - 6 * eta) / l)
    print("worst for the ground state: slope %.4f, maximum %.4f, mean %.4f, cut %.4f, shorter interval %.4f" % tuple(w))


walk(); example(); state()
