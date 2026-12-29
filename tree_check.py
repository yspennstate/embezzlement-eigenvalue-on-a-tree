# Two tests (numpy).
# exact: the best overlap for rank n, found by iteration from random starts, against the largest eigenvalue of the best tree with n vertices,
#        over all trees of words that do not begin with the letter 1.
# walk:  the number Lam(L) from the recursion 1/g(x) = 2 - 2 e - sum_j mu_j g(x + c_j), g = 0 beyond L, against explicit n.
import math, os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

R = np.random.default_rng(7)


def overlap(p, mu):
    q = np.sort(np.outer(p, mu).ravel())[::-1][:len(p)]
    return float(np.sqrt(np.sort(p)[::-1] * q).sum())


def best_state(n, mu, starts=60, steps=400):                 # alternate: fix the order of the products, take the top eigenvector
    top = 0.0
    for s in range(starts):
        p = np.sort(R.dirichlet(np.full(n, 10 ** R.uniform(-1, 1))))[::-1]
        for _ in range(steps):
            Q = np.outer(p, mu); o = np.argsort(-Q.ravel(), kind="stable")[:n]; i, j = np.unravel_index(o, Q.shape)
            B = np.zeros((n, n)); np.add.at(B, (np.arange(n), i), np.sqrt(mu[j])); w, v = np.linalg.eigh((B + B.T) / 2)
            new = np.sort(v[:, -1] ** 2)[::-1]
            if abs(new - p).max() < 1e-13: break
            p = new
        top = max(top, overlap(p, mu))
    return top


def best_tree(n, mu):                                        # all prefix-closed sets of n words, root = empty word with a loop
    k = len(mu); seen = {frozenset([()])}
    for _ in range(n - 1):
        new = set()
        for W in seen:
            for w in W:
                for j in range(k):
                    if w == () and j == 0: continue
                    if w + (j,) not in W: new.add(W | {w + (j,)})
        seen = new
    top = 0.0
    for W in seen:
        W = sorted(W, key=len); ix = {w: a for a, w in enumerate(W)}; B = np.zeros((n, n)); B[0, 0] = math.sqrt(mu[0])
        for w in W[1:]: a, b = ix[w], ix[w[:-1]]; B[a, b] = B[b, a] = math.sqrt(mu[w[-1]]) / 2
        top = max(top, float(np.linalg.eigvalsh(B)[-1]))
    return top, len(seen)


def exact():
    for mu in ([0.5, 0.5], [0.7, 0.3], [0.9, 0.1], [0.5, 0.3, 0.2], [0.6, 0.3, 0.1]):
        mu = np.array(mu)
        for n in range(2, 8 if len(mu) == 2 else 7):
            a, (b, m) = best_state(n, mu), best_tree(n, mu)
            print("exact mu %s n %d iteration %.10f best of %d trees %.10f difference %.1e" % (mu.tolist(), n, a, m, b, b - a), flush=True)


def lam(L, T):                                               # letters of integer size c = 1, 2, ... with weight T(c) - T(c+1)
    t = np.array([T(c) for c in range(1, L + 2)]); m = t[:-1] - t[1:]
    def positive(e):
        g = np.zeros(L + 1)
        for x in range(L, -1, -1):
            r = 2 - 2 * e - float(m[:L - x] @ g[x + 1:])
            if r <= 0: return False
            g[x] = 1 / r
        return True
    lo, hi = 0.0, 1.0
    for _ in range(45):
        e = (lo + hi) / 2
        if positive(e): lo = e
        else: hi = e
    return lo


def walk():
    S = math.pi ** 2 / 6
    for L in (40, 160, 640, 1280):
        e = lam(L, lambda c: 1.0 / c ** 2); print("walk T(c) = 1/c^2, L = %d: Lam %.6e  2 L^2 Lam / S^2 = %.4f" % (L, e, 2 * L * L * e / S ** 2), flush=True)


for f in sys.argv[1:] or ("exact", "walk"): globals()[f]()
